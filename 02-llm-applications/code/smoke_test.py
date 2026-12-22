"""Run with `python smoke_test.py` from the code/ folder to check the setup."""
from common import ScriptedModel, call, get_model, user

model = get_model(ScriptedModel([("refund", "Refunds arrive within 5 business days."), ("ship", "Standard shipping takes 3-5 business days.")]))

reply = model.complete("How long does a refund take?", system="You are Helpline, a support assistant.")
print(reply.text)
print(f"tokens in/out: {reply.input_tokens}/{reply.output_tokens}, stop: {reply.stop_reason}")

print("".join(model.stream([user("How long does shipping take?")])))

tool_model = ScriptedModel.replay([call("get_weather", city="Stockholm"), "It is 4 degrees in Stockholm."])
first = tool_model.chat([user("Weather in Stockholm?")], tools=[{"name": "get_weather", "description": "Current weather.", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}])
print(first.stop_reason, first.tool_calls[0].name, first.tool_calls[0].args)
print("ok")
