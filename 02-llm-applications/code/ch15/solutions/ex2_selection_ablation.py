"""Exercise 2: what do the reference hop and the widening step each contribute?

Run from code/:  python -m ch15.solutions.ex2_selection_ablation
"""

from ch15.compare_designs import run

if __name__ == "__main__":
    print(f"{'reference hop':<15}{'widen':<8}{'correct':>8}{'wrong abst.':>13}{'calls':>7}{'$ per 1,000 q':>15}   wrongly abstained")
    for hop in (False, True):
        for widen in (False, True):
            r = run(mode="selected", follow_references=hop, widen=widen)
            print(f"{str(hop):<15}{str(widen):<8}{r.count('correct'):>5}/25{r.count('wrong abstention'):>13}{r.calls:>7}"
                  f"{r.usd / 25 * 1000:>15.2f}   {r.ids('wrong abstention')}")
