# Chapter 8: Code execution and sandboxes

## What you will learn

- Why agents write and run code, and what that adds to a fixed set of tools.
- The four ways generated code hurts you: destroyed files, leaked secrets, network abuse and runaway processes.
- What a sandbox is, the three isolation levels (process, container, microVM) and what each one stops.
- How to set resource limits, network policy, filesystem scope and secret handling for code you did not write.
- How to feed errors and timeouts back so the agent repairs its own code, and when to stop it trying.
- How the same design runs on a hosted sandbox service, shown with Modal Sandboxes.

So far every action an agent took went through a tool you wrote: look up an order, read a file, run the tests. This chapter gives the agent the most general tool there is, the ability to run code it has just written. It is also the most dangerous one, so most of the chapter is about containment.

All code is in `code/ch08/`. The agent is Buildr, which builds and edits web apps from chat instructions and runs the code it writes.

## Why agents write and run code

**Code execution** means the agent produces a program or a command as text, your system runs it, and the output goes back to the model as a tool result. There are three reasons to allow it.

**Computation.** Language models are unreliable at arithmetic and exact string handling. Asked for the average of 4,000 order totals, a model that writes `sum(totals) / len(totals)` and runs it will be right; a model that reads 4,000 numbers and answers from memory will not.

**Data work.** Filtering a CSV, joining two files, reshaping JSON, drawing a chart. One script replaces dozens of tool calls, and the data never has to pass through the context window. Chapter 7 showed what large tool results cost; with code execution the 50 MB file stays on disk and only the ten-line answer enters the conversation.

**Building software.** For a coding agent, running code is how it finds out whether its work is correct. Buildr writes a function, runs the tests, reads the failure and fixes it. Without execution it can only guess.

The trade is generality for control. A `refund_order` tool can do one thing and you can check its arguments. A `run_python` tool can do anything Python can do, and its argument is a program.

## What can go wrong

Treat code written by a model as untrusted code. The model is not malicious, but it makes mistakes, and it can be steered: chapter 15 covers prompt injection, where text the agent reads (a web page, a file in the repository, a customer email) contains instructions that the model follows. If the agent can run code, an injected instruction becomes an injected program.

Four kinds of damage:

- **Destroying files.** `rm -rf` in the wrong directory, a migration script run against the wrong database, a "cleanup" that deletes the user's uncommitted work.
- **Leaking secrets.** The process running the agent holds API keys and credentials. Code started from that process can read them and print them, write them into a file that gets committed, or send them somewhere.
- **Network abuse.** Sending private data out, downloading and running something, scanning or attacking other machines from your address, or simply calling a paid API in a loop.
- **Runaway processes.** An infinite loop, a process that forks until the machine stops responding, a log that fills the disk, a computation that takes all the memory.

The first part of `ch08/risks.py` shows how little it takes. The agent's host process has a deploy token in its environment (a fake one here), and the naive way to run code is `subprocess.run`, which passes the whole environment to the child:

```text
1. No sandbox: subprocess.run with everything inherited
   read the deploy token from the environment -> tok_demo_not_a_real_secret
```

One line of generated code, `print(os.environ)`, and the token is in the conversation, in your logs, and in whatever the model does next.

## A sandbox and its interface

A **sandbox** is an environment for running code in which what the code can read, write, reach and consume is restricted to what you allowed. **Isolation** is the property that code inside cannot affect, or see, things outside: other files, other processes, the network, the host.

Whatever provides the isolation, an agent needs the same few operations from it:

```python
class Sandbox(Protocol):
    def write_file(self, relative: str, text: str) -> None: ...
    def read_file(self, relative: str) -> str: ...
    def list_files(self) -> list[str]: ...
    def run(self, argv: list[str], wall_seconds: float | None = None) -> ExecResult: ...
```

Files go in, a command runs, a result and files come out. Buildr's tools are written against this interface, so the sandbox behind it can be swapped without touching the agent. This chapter builds a local one first and replaces it with a hosted one in the tool walkthrough.

## Building a local sandbox

`ch08/sandbox.py` runs code as a child process in a temporary directory with limits.

**The local sandbox is not a security boundary.** The code it runs is an ordinary process of your user on your machine. It protects against accidents, not against code that is trying to get out, and the demonstration below shows exactly what gets through. Use it to develop and test an agent with code you would be willing to run directly. For anything else, use the stronger isolation described in the next section.

With that said, it implements each control in its simplest form, which is the clearest way to see what the controls are.

**A directory of its own.** Each sandbox gets a fresh temporary directory, and the file methods refuse paths that resolve outside it:

```python
def path(self, relative: str) -> Path:
    """Resolve a path and refuse anything outside the sandbox directory."""
    target = (self.root / relative).resolve()
    if not target.is_relative_to(self.root):
        raise PermissionError(f"{relative!r} is outside the sandbox")
    return target
```

**A clean environment.** The child gets a new environment built from scratch. Nothing is inherited except `PATH`:

```python
def _environment(self) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(self.root),
        "TMPDIR": str(self.root),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        **self.env,
    }
```

**Resource limits.** A **resource limit** is a cap on what a process may consume. On POSIX systems a process can set limits on itself with `setrlimit`, and they are inherited by anything it starts. The sandbox sets them in the child just before the command begins:

```python
wanted = {
    "RLIMIT_CPU": self.limits.cpu_seconds,
    "RLIMIT_AS": self.limits.memory_mb * 2**20,
    "RLIMIT_FSIZE": self.limits.file_mb * 2**20,
    "RLIMIT_NOFILE": self.limits.open_files,
}
for name, value in wanted.items():
    try:
        resource.setrlimit(getattr(resource, name), (value, value))
    except (ValueError, OSError, AttributeError):
        pass  # this operating system does not allow the limit
```

**A wall-clock timeout.** CPU limits do not catch a process that is waiting, so there is also a limit on real time. The child is started in its own process group so that when time is up, it and anything it spawned are killed together:

```python
try:
    stdout, stderr = process.communicate(timeout=wall)
except subprocess.TimeoutExpired:
    timed_out = True
    os.killpg(process.pid, signal.SIGKILL)
    stdout, stderr = process.communicate()
```

**Bounded output.** Stdout and stderr are clipped to 4,000 characters, keeping the end, where the error usually is.

Here is what that stops and what it does not:

```text
$ python -m ch08.risks
...
2. LocalSandbox: what it stops
   read the deploy token from the environment   -> not set
   sleep forever                                -> killed at the wall-clock limit
   spin the CPU forever                         -> killed by SIGXCPU
   write a 50 MB file                           -> OSError: [Errno 27] File too large
   print 5 MB of output                         -> kept 4,039 characters
   file tool asked for ../../etc/hosts          -> PermissionError: '../../etc/hosts' is outside the sandbox

3. LocalSandbox: what it does NOT stop
   code opens a file outside the sandbox        -> Ana Ruiz,ana@example.com
   code opens a network connection              -> connected
   code allocates 1 GB of memory                -> allocated

resource limits this operating system accepts: RLIMIT_CPU=yes, RLIMIT_AS=no, RLIMIT_FSIZE=yes, RLIMIT_NOFILE=yes
```

This output is from macOS, which does not let a process lower its address-space limit; on Linux the 1 GB allocation fails with `MemoryError`. The other two lines in part 3 are the same on every system. The path check guards the agent's file tools, not the code: a program that calls `open("/any/path")` is limited only by your user's permissions. And nothing here restricts the network. A process cannot reliably take those abilities away from its own children using only the standard library. That takes help from the operating system kernel, which is what the next two isolation levels provide.

## Isolation levels

| Level | What it is | Stops | Does not stop |
| --- | --- | --- | --- |
| Process | A child process with limits, as above | Accidental runaway loops, leaking the parent's environment | Reading your files, using the network, anything your user can do |
| Container | A process the kernel shows a private filesystem, process list and network, with enforced quotas | Seeing or writing host files, seeing other processes, using more than its quota, network access you did not grant | An attack on the host kernel itself, which the container shares |
| MicroVM | A small virtual machine with its own kernel, on hardware virtualisation | The above, and attacks that need the host kernel: the guest only talks to a narrow virtual hardware layer | Bugs in the hypervisor (a much smaller target); anything you allowed through the network or mounted in |

A **container** is the unit Docker made familiar. On Linux it is built from two kernel features: namespaces, which give the process its own view of the filesystem, process IDs and network, and cgroups, which enforce quotas on CPU, memory and process count. It starts quickly and is cheap. Its weakness for this use is that every container makes system calls directly to the one host kernel. A kernel bug that can be reached from inside is a way out, and running arbitrary code from strangers is precisely the workload that goes looking for one.

A **microVM** closes that gap by giving each sandbox its own guest kernel inside a lightweight virtual machine, designed to start fast enough to create one per task. Firecracker is the best-known example. Between the two sits the approach taken by gVisor: a container whose system calls are intercepted and served by a separate user-space kernel, so that the code never talks to the host kernel directly.

Which to use follows from whose code it is and what sits next to it. For code your own agent writes while a developer watches, on that developer's machine, a container is a common choice. For code from many users' agents on shared infrastructure, where one tenant must never reach another's data, use a microVM or a system-call-intercepting runtime. Most teams get there by using a sandbox service, not by operating one.

Isolation level is only the wall. The settings in the next four sections matter at every level, and a microVM with the production database password inside it and open internet access is not safe.

## Resource limits

Decide four numbers for every execution and enforce them outside the code:

- **Time.** A wall-clock limit per command (seconds for a test run) and a lifetime for the sandbox as a whole (minutes), so that an abandoned session does not run for a week.
- **Memory.** A hard cap, after which the process is killed. Without it one sandbox can push its neighbours into swap.
- **CPU.** A share or a core count. This is about fairness and cost more than safety.
- **Disk.** A quota on the writable filesystem, plus the limit on output size you saw above. Also cap the number of processes, which is what stops a fork bomb.

In a container or microVM these are enforced by cgroups or by the size of the virtual machine, and they hold for everything inside, however many processes the code starts. That is the difference from `setrlimit`, which is per process and which, as the macOS output showed, you cannot rely on everywhere.

Set limits to fit the task and say what they are in the tool description. An agent that knows a run is limited to 3 seconds can choose to run one test file, not the whole suite.

## Network policy

A **network policy** is the rule for which connections the sandbox may open. Traffic leaving the sandbox is called **egress**, and it is the channel for most of the serious failures: data sent out, payloads fetched in, other systems attacked.

The safe default is no network at all. Most code an agent needs to run (compute, transform, test) needs none. When a task does need it, grant an allowlist of destinations: the package index to install dependencies, one specific API. Everything else stays blocked, and that includes your own internal network and the cloud provider's metadata address, which hands out credentials to anything that asks from inside a virtual machine.

Two practical points. Installing packages is the usual reason people open the network; you can avoid it by building the dependencies into the sandbox image ahead of time, so that the running sandbox needs no access. And an allowlist by domain is only as tight as the domains on it: a site that accepts uploads, or DNS queries themselves if resolution is unrestricted, can carry data out. Chapter 15 returns to egress as the last line of defence against prompt injection.

Inbound connections are a separate setting. Buildr needs one, because the user wants to preview the app the agent built. Expose only the one port, through the provider's tunnel, to the one user.

## Filesystem scoping

The sandbox should contain the files the task needs and nothing else. For Buildr that is a copy of the user's project. It is not the user's home directory, the other customers' projects or the host's Docker socket (mounting that gives the code control of the host).

Rules that hold up well: copy or mount only the project; mount reference data read-only; give the agent one writable working directory; and treat the sandbox's disk as disposable, so that anything worth keeping is explicitly copied out. If the agent works on a real repository, do the work on a branch or a copy, so that the worst outcome of a bad command is a discarded sandbox.

## Keeping secrets out

The simplest rule is the best one: no credential that matters ever enters the sandbox. The demonstration above showed the first step, a clean environment. The same applies to files (`~/.aws`, `.env`, SSH keys, `.git/config` with a token in the URL) and to the project copy itself.

Code often does need to do something privileged: push a branch, deploy a preview, query a database. Three patterns, in order of preference:

1. **Do it outside.** The privileged action is a tool that runs in your trusted process, with its own checks. The sandboxed code produces the files; a `deploy_preview` tool, holding the deploy token, ships them. The token never goes in.
2. **Inject at the edge.** The sandbox's outbound traffic passes through a proxy you control, which adds the credential to requests for one allowed host. The code makes the call but never sees the key.
3. **Narrow and short-lived.** If a credential must go inside, make it one that can do one thing, on one resource, for a few minutes: a read-only token for one repository, a database user restricted to one schema.

Assume that anything inside the sandbox can end up in the model's context and from there in your logs.

## Files in, results out

The interface has `write_file` and `read_file` for a reason: every sandbox needs a deliberate path for data in both directions. Inputs are copied or mounted in at the start. Outputs come back in two forms. Stdout and stderr return as the tool result, clipped, for the model to read. Files the code produced (a chart, a built site, a patched project) are fetched by your code and stored where the user can get them.

Keep those two apart. A 30 MB build artefact should never pass through the model as text. The model needs to know the file exists, its path and its size. Treat what comes out as untrusted as well: an output file is data produced by code you did not write, so check its size and type before handing it to anything else.

## Stateful sessions and one-shot runs

There are two ways to use a sandbox across the steps of a task.

```text
$ python -m ch08.sessions
One-shot: every run gets a new, empty sandbox
  step 1: wrote summary.json
  step 2: FileNotFoundError: [Errno 2] No such file or directory: 'summary.json'

Session: one sandbox for the whole task
  step 1: wrote summary.json
  step 2: average order: 6624 cents
  result out: {"orders": 4, "revenue_cents": 26497}
  variables do not carry over: NameError: name 'totals' is not defined. Did you mean: 'locals'?
  after close, the directory exists: False
```

A **one-shot** run creates a sandbox, runs one piece of code and destroys it. Nothing persists, so nothing can go stale or be left behind by a previous step, and no step can be affected by another user's leftovers. It suits self-contained calculations.

A **stateful session** keeps one sandbox for the whole task. Files, installed packages and running servers persist between calls, which is what a coding agent needs: edit, test, edit, test, against the same project. The costs are lifetime management (the session must be closed, and must expire when the agent crashes), money while it idles, and state the model has to keep track of.

The output shows a second, finer distinction. In the session, files carried over but the Python variable `totals` did not, because each call started a new interpreter. Keeping variables alive needs a long-running interpreter inside the session, the way a notebook works; exercise 4 builds one. Whichever you provide, say so in the tool description, as Buildr's does: "Files persist between calls; variables do not." A model that assumes the wrong one wastes steps discovering it.

If a session can outlive the process that owns it, record its ID with the run's checkpoint (chapter 10), so that a resumed agent reconnects to its sandbox or knows to rebuild it.

## Case: Buildr repairs its own code

Buildr is asked to add tag pages to a blog: a `slugify` function that turns a tag such as `C++ & Rust!` into a URL slug, and a `page_count` function for pagination. It has five tools, all backed by one sandbox session: `read_file`, `search`, `edit_file`, `run_tests` and `run_python`. `run_tests` runs the project's real test suite with pytest inside the sandbox, limited to 3 seconds.

The agent is scripted, as elsewhere in the book. Its first drafts are fixed in advance and contain two bugs. Its repairs are conditional: it takes a repair step only when the latest test result in the conversation shows a failure, so the loop you see is driven by what the sandbox returned. A live model would write different first drafts and different fixes.

```text
$ python -m ch08.repair_loop
 1. read_file(blog/posts.py)
 2. edit_file(blog/text.py)
 3. edit_file(tests/test_text.py)
 4. run_tests()
      exit code 1
      stdout:
      ..FF                                                                     [100%]
      =================================== FAILURES ===================================
      __________________________ test_extra_spaces_collapse __________________________
      tests/test_text.py:9: in test_extra_spaces_collapse
          assert slugify("  Machine  Learning ") == "machine-learning"
      E   AssertionError: assert '--machine--learning-' == 'machine-learning'
      E     
      E     - machine-learning
      E     + --machine--learning-
      E     ? ++       +         +
      _________________________ test_punctuation_is_dropped __________________________
      tests/test_text.py:13: in test_punctuation_is_dropped
          assert slugify("C++ & Rust!") == "c-rust"
      E   AssertionError: assert 'c++-&-rust!' == 'c-rust'
      E     
      E     - c-rust
      E     + c++-&-rust!
      =========================== short test summary info ============================
      FAILED tests/test_text.py::test_extra_spaces_collapse - AssertionError: asser...
      FAILED tests/test_text.py::test_punctuation_is_dropped - AssertionError: asse...
      2 failed, 2 passed
 5. edit_file(blog/text.py)
 6. run_tests()
      exit code 0
      stdout:
      ....                                                                     [100%]
      4 passed
 7. edit_file(blog/pages.py)
 8. edit_file(tests/test_pages.py)
 9. run_tests()
      TIMED OUT: killed after 3 seconds. The code did not finish; look for a loop that never ends or a call that waits forever.
10. edit_file(blog/pages.py)
11. run_tests()
      exit code 0
      stdout:
      ......                                                                   [100%]
      6 passed
12. run_python(<snippet>)
      exit code 0
      stdout:
      6 tag pages: ai-agents, c-rust, engineering, launch-notes, machine-learning, security

final: Done. slugify and page_count are in, with tests, and the suite passes. There will be 6 tag pages: ai-agents, c-rust, engineering, launch-notes, machine-learning, security.
model calls: 13 | tool calls: 12 | stop: final
files in the sandbox: blog/pages.py, blog/posts.py, blog/text.py, tests/test_pages.py, tests/test_posts.py, tests/test_text.py
```

The first draft of `slugify` replaced spaces with hyphens and did nothing else. Step 4's result tells the agent what it needs: which tests failed, the expected value and the actual one. At step 5 it rewrites the function with a regular expression and step 6 passes.

The second bug is the more instructive one. The first draft of `page_count` contained `total - size` where it meant `total -= size`, so the loop never ends. Without a time limit, step 9 would hang the agent, and the user, forever. With it, the process is killed after 3 seconds and the agent receives a result it can act on. At step 12 it uses `run_python` for a computation, counting distinct slugs, where a model's guess would have been unreliable.

### Feeding errors back

Chapter 2 established that errors go back to the model as results. For code execution, three details decide whether the agent can use them.

**Say what happened before showing output.** `ExecResult.as_text` leads with one of three outcomes: an exit code, a kill by a resource limit, or a timeout. A timeout produces no traceback, so the sandbox writes the explanation itself and adds a hint:

```python
if self.timed_out:
    head = f"TIMED OUT: killed after {wall_seconds:g} seconds. The code did not finish; look for a loop that never ends or a call that waits forever."
elif self.killed_by():
    head = f"KILLED by {self.killed_by()}: a resource limit was exceeded."
else:
    head = f"exit code {self.exit_code}"
```

An empty result or a bare `-9` tells the model nothing, and a common reaction is to run the same code again.

**Keep the useful part of the output.** Tracebacks end with the error, so clip from the front. Remove what varies without meaning: `run_tests` strips pytest's timing ("in 0.02s"), which changes on every run. Chapter 7 covered why stable, short results matter.

**Bound the loop.** A repair loop can fail to converge: the agent makes an edit that changes nothing, runs the tests, and repeats. The general step limit will stop it eventually, but a specific budget stops it sooner and gives a better ending. Exercise 2 wraps `run_tests` so that three failing runs in a row return "stop editing and report what you tried", and the agent hands back with the last error.

One caution about what a passing run proves. In this case the agent wrote the tests as well as the code. Tests the agent wrote check that the code does what the agent thought was wanted. Chapter 7's run passed its suite while breaking the user's rule. Where you can, run tests the agent cannot edit, or have the user's acceptance criteria checked separately (chapter 5's external verification).

## Computer-use agents

**Computer use** is an agent that operates a graphical interface as a person would. The loop is the one from chapter 2 with different tools: the model is sent a screenshot, replies with an action such as "click at (412, 230)" or "type this text", your code performs it on a real or virtual desktop, and the next screenshot is the tool result. It lets an agent use software that has no API. It is slower and less reliable than calling an API, because every step involves reading a picture.

Everything in this chapter applies to it with more force. A browser signed in to the user's accounts is the whole of their digital life, and every web page the agent looks at is untrusted input that may contain instructions. Anthropic's documentation for its computer-use tool says to run it in a sandboxed environment such as a dedicated virtual machine or container with minimal privileges. Give the agent its own machine and browser profile, with only the accounts the task needs, restricted egress, and human confirmation for purchases, messages and anything else irreversible (chapter 12).

## Tool walkthrough: Modal Sandboxes

Modal is a cloud platform for running code, and its Sandboxes are containers created on demand through an API for running untrusted code. This is the hosted replacement for `LocalSandbox`. The code is in `ch08/modal_sandbox.py`. It was written from Modal's documentation, checked on 1 December 2026: the [Sandboxes guide](https://modal.com/docs/guide/sandboxes), [networking](https://modal.com/docs/guide/sandbox-networking), [file access](https://modal.com/docs/guide/sandbox-files) and the [`modal.Sandbox` reference](https://modal.com/docs/reference/modal.Sandbox). **It was not executed for this book**, because running it needs a Modal account. Running the module performs only an offline check that the arguments and attributes it uses exist in the installed package (`modal` 1.7.0).

Creating the sandbox is where the chapter's settings appear as arguments:

```python
arguments: dict[str, Any] = {
    "app": modal.App.lookup(APP_NAME, create_if_missing=True),
    "image": modal.Image.debian_slim().pip_install("pytest"),  # what is installed inside
    "workdir": "/project",
    "timeout": 10 * 60,  # the sandbox is destroyed after 10 minutes whatever happens
    "idle_timeout": 120,  # or after 2 minutes with nothing running
    "cpu": 1.0,  # cores
    "memory": 1024,  # MiB
}
if allow_pypi:
    arguments["outbound_policy"] = modal.OutboundPolicy(
        routes=[
            modal.OutboundRoute.tls(domains=["pypi.org", "files.pythonhosted.org"]),
            modal.OutboundRoute.any().block(),
        ]
    )
else:
    arguments["block_network"] = True  # no outbound connections at all
...
self.sandbox = modal.Sandbox.create(**arguments)
```

Mapping this to the chapter:

- **Isolation.** The documentation says Sandboxes run on gVisor by default and can instead run on a virtual-machine runtime with its own Linux kernel. Either is a real boundary, which the local sandbox is not.
- **Image.** Dependencies are installed when the image is built, so the running sandbox does not need the network to get pytest.
- **Limits.** `timeout` is the sandbox's maximum lifetime (the documented default is 5 minutes and the maximum 24 hours); `idle_timeout` ends it when nothing is running; `cpu` and `memory` size it.
- **Network policy.** Read this part of the documentation carefully: by default a Modal Sandbox *can* make outbound connections to public addresses. `block_network=True` turns all outbound access off. An `OutboundPolicy` is the allowlist form: the routes above permit TLS to the package index and block everything else. Inbound connections are closed unless you open a port.
- **Secrets.** Nothing from your machine's environment is present. The documentation shows `secrets=[...]` for passing values in; by this chapter's rule you would pass none.

The four interface methods are thin wrappers:

```python
def write_file(self, relative: str, text: str) -> None:
    directory = "/project/" + relative.rsplit("/", 1)[0] if "/" in relative else "/project"
    self.sandbox.filesystem.make_directory(directory)
    self.sandbox.filesystem.write_text(text, f"/project/{relative}")
    self._files.add(relative)

def run(self, argv: list[str], wall_seconds: float | None = None) -> ExecResult:
    started = time.monotonic()
    process = self.sandbox.exec(*argv, workdir="/project", timeout=int(wall_seconds or 10))
    stdout, stderr = process.stdout.read(), process.stderr.read()
    exit_code = process.wait()
    ...
```

`sandbox.exec` runs a command in the existing sandbox, so this is a stateful session: files persist between calls until `sandbox.terminate()`. `sandbox.filesystem` moves files in and out, and the reference also lists `snapshot_filesystem()`, which saves the disk as an image that a later sandbox can start from. With this class, `BuildrWorld(ModalSandbox(), python="python")` would run the same agent and the same tools with the code executing in Modal's cloud. Because it was not executed, details such as how a timed-out `exec` reports itself are untested here; the class treats a non-zero exit at the time limit as a timeout, and you should verify that against a real run.

What the service replaces is `sandbox.py`, and what it adds is the boundary: kernel-level isolation, enforced quotas and a network policy, none of which the local version could provide. What it does not replace is your judgement about the settings. Alternatives: E2B offers sandboxes for agents, described in its documentation as Linux virtual machines created on demand; and model providers offer hosted code execution as a built-in tool, such as Anthropic's code execution tool, where the code runs in a container on the provider's side and you manage no sandbox at all, in exchange for less control over the environment.

## Common mistakes

- **Calling a subprocess a sandbox.** A child process with a timeout stops accidents. It does not stop code from reading your files or using the network.
- **Inheriting the environment.** The default for most ways of starting a process passes every variable, including credentials, to the child.
- **Leaving the network on because installs need it.** Build dependencies into the image, or allow only the package index.
- **Forgetting the metadata address and the internal network.** A sandbox in your cloud account can reach things the public internet cannot.
- **Mounting too much.** The home directory, the whole repository host, the Docker socket. Mount the project and nothing else.
- **No wall-clock limit.** CPU limits do not catch a process that is waiting. One hung run blocks the agent indefinitely.
- **Returning a bare failure.** An empty result on timeout leads to the same code being run again. Say what happened and why.
- **Unbounded repair loops.** Without a failure budget an agent can burn its whole step limit on one bug.
- **Sessions that never die.** Give every sandbox a lifetime and an idle timeout; record its ID so a restarted agent can find or replace it.
- **Trusting tests the agent wrote.** They pass by construction. Keep some checks outside the agent's reach.
- **Passing large outputs through the model.** Return a path and a size; move the file yourself.

## Summary

Running code lets an agent compute exactly, process data without loading it into context, and verify the software it builds. It also means running untrusted programs, which can destroy files, leak secrets, abuse the network and consume a machine. A sandbox restricts what code can read, write, reach and consume, behind a small interface: files in, command, result and files out. A child process with limits is enough for development and is not a security boundary; containers add kernel-enforced separation and quotas; microVMs and system-call-intercepting runtimes add protection against attacks on the shared kernel. At every level you set the same things: time, memory, CPU and disk limits; no network by default and an allowlist when needed; only the task's files; no secrets inside. Sessions keep state between steps and need lifetimes; one-shot runs keep nothing. Errors and timeouts return to the model as clear results so that it repairs its own code, within a budget. Computer-use agents run the same loop on a screen and need the same isolation.

## Terms introduced

- **code execution**: an agent capability in which the model writes a program or command, the system runs it, and the output is returned as a tool result.
- **sandbox**: an environment for running code in which what the code can read, write, reach and consume is restricted to what was allowed.
- **isolation**: the property that code inside an environment cannot see or affect files, processes, networks or hosts outside it.
- **container**: a process given a private view of the filesystem, processes and network, with enforced quotas, by the host kernel it shares.
- **microVM**: a lightweight virtual machine with its own kernel, built to start quickly enough to create one per task.
- **resource limit**: a cap on the time, memory, CPU, disk or processes that code may consume, enforced from outside the code.
- **network policy**: the rule for which network connections a sandbox may open or accept.
- **egress**: network traffic leaving the sandbox for the outside.
- **computer use**: an agent operating a graphical interface through screenshots and mouse and keyboard actions.

## Interview questions

**1. Your agent needs to run Python that the model writes. Walk through the risks and your controls.**
The risks are destroyed files, leaked secrets, network abuse and runaway resource use, and the code must be treated as untrusted because the model errs and can be steered by injected text. Controls: run in a sandbox with kernel-level isolation, not a bare subprocess; mount only the task's files; start with a clean environment and no credentials; block network egress by default and allowlist specific hosts if needed; enforce time, memory, CPU, disk and process limits; give the sandbox a lifetime; and return clipped output to the model.

**2. What is the difference between a container and a microVM for this purpose, and when does it matter?**
A container is isolated by the host kernel it shares, using namespaces and cgroups, so a kernel vulnerability reachable from inside can lead to escape. A microVM has its own guest kernel and reaches the host only through a small virtual hardware interface. The difference matters when the code is adversarial or comes from many tenants on shared machines; for a single developer's own agent on their own machine a container is commonly accepted.

**3. The generated code needs to call an internal API that requires a key. How do you handle the key?**
Prefer not to put it in the sandbox: make the API call a tool that runs in the trusted process and returns the result. If the code itself must make the call, route the sandbox's egress through a proxy that adds the key for that one host, so the code never sees it. As a last resort, pass a credential scoped to that one action and valid for minutes. Assume anything inside the sandbox can be printed into the model's context and the logs.

**4. Why is "the network is off" not always achievable, and what do you do then?**
Some tasks need to install packages or call a service. Build dependencies into the image in advance so that runtime needs no access. For what remains, allowlist exact destinations and block everything else, including internal ranges and the cloud metadata address. Know that a domain allowlist can still leak through any allowed site that accepts data, and log egress.

**5. When would you use a stateful sandbox session and when a fresh sandbox per execution?**
A session when steps build on each other: a coding agent editing and testing one project, a data analysis that loads a file once. One-shot when each execution is self-contained, when you want no chance of leftover state, or when isolation between requests matters more than speed. Sessions need lifetime and idle limits, cleanup on crash, and a clear statement to the model of what persists (files, usually; interpreter variables, only if you keep the interpreter alive).

**6. An agent's test run hangs. What should the system do, and what should the model see?**
Kill the process group at a wall-clock limit set outside the code. Return a result that says it timed out, after how long, and that this usually means a loop that does not end or a blocking call, plus any output captured. Do not return an empty string or only a signal number. Count consecutive failures and stop the repair loop after a few, returning control with the last error.

**7. How is a computer-use agent different from a tool-calling agent, and what extra risk does it carry?**
The loop is the same, but the observation is a screenshot and the actions are clicks and keystrokes on a real interface. It works with software that has no API and is slower and more error-prone. The extra risk is breadth: a desktop or logged-in browser reaches everything the user can, and every page viewed is untrusted input. It needs its own isolated machine and profile, minimal accounts, restricted egress and confirmation for irreversible actions.

**8. The agent's tests pass. Is the task done?**
Not necessarily. If the agent wrote the tests, they encode its own understanding, including its misunderstandings. Passing shows the code is consistent with the tests. Use tests the agent cannot modify, checks derived from the user's stated criteria, or review, for anything that matters.

## Exercises

Solutions are in `code/ch08/solutions/`.

1. **Command allowlist.** Subclass `LocalSandbox` so that `run` refuses any command except `python -m pytest ...` and `python -c ...`, returning the refusal as a result the agent can read. Try it with `curl`, `pip install` and `rm`. State what this control still does not prevent. (`ex1_command_allowlist.py`)
2. **Repair budget.** Wrap the `run_tests` tool so that three failing runs in a row return an error telling the agent to stop and report. Script an agent that never fixes the bug and show that the run ends after 9 tool calls with a useful final message. (`ex2_repair_budget.py`)
3. **Acceptance checks.** Write `check_sandbox(sandbox, ...)` that tests five properties of any object with the `Sandbox` interface: environment hidden, runaway loop stopped, outside files unreadable, outbound connections blocked, outside writes refused. Run it on `LocalSandbox` and explain the result. (`ex3_acceptance_checks.py`)
4. **A Python session.** Build a `PythonSession` that keeps one interpreter alive inside a `LocalSandbox` so that variables persist between cells, with a per-cell time limit. Show what happens to variables and to files when a cell times out. (`ex4_python_session.py`)
