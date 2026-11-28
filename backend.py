from fastapi import FastAPI, Request
from trial1 import work
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessageChunk, HumanMessage

# from trial1 import work
app = FastAPI()
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


@app.post("/chat")
async def chat(req: Request):
  data = await req.json()
  config = {"configurable": {"thread_id": data.get("thread_id", "1")}}
  state = {"messages": [HumanMessage(content=data["message"])]}

  def gen():
    for chunk, meta in work.stream(state, config=config, stream_mode="messages"):
      if (
          meta.get("langgraph_node") == "chat_node"
          and isinstance(chunk, AIMessageChunk)
          and chunk.content
      ):
        yield chunk.content

  return StreamingResponse(gen(), media_type="text/plain")