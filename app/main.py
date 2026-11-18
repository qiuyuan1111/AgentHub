from fastapi import FastAPI,Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel,Field,field_validator


from app.memory import get_recent_history, add_message, get_summary, get_history, clear_session_memory
from app.llm import chat_with_tools
from app.memory_manager import update_summary_if_needed
from app.config import MAX_HISTORY_TURNS
from app.schemas import ApiResponse
from app.exceptions import AppException
from app.logger import get_logger
from app.config import MEMORY_BACKEND
from app.memory import check_memory_store_health
from fastapi.exceptions import RequestValidationError

from contextlib import asynccontextmanager

import time
import uuid

logger = get_logger(__name__)

def initialize_rag() -> None:

    from app.rag import warmup_rag_models

    warmup_rag_models()

# 在 FastAPI 应用正式接收请求之前，执行启动前置校验；校验失败直接阻止服务启动。
@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info(
        "开始检查会话存储 | backend=%s",
        MEMORY_BACKEND
    )

    try:
        healthy = check_memory_store_health()
        if not healthy:
            raise RuntimeError("会话存储健康检查未通过")

    except Exception:
        logger.exception(
            "会话存储健康检查失败 | backend=%s",
            MEMORY_BACKEND
        )
        raise # 上抛给 FastAPI 用于阻止 FastAPI 启动

    logger.info(
        "会话存储健康检查通过 | backend=%s",
        MEMORY_BACKEND
    )

    logger.info("开始初始化 RAG")

    try:
        initialize_rag()

    except Exception:
        logger.exception("RAG 初始化失败")
        raise

    logger.info("RAG 初始化完成")

    # 到这里说明启动检查全部通过
    # `yield`：控制权交给 FastAPI，服务启动成功，开始接收 HTTP 请求
    yield


from app.request_context import (
    set_request_id,
    reset_request_id
)

# 创建一个 Web 后端应用
app = FastAPI(
    lifespan=lifespan
)

@app.middleware("http")
async def request_context_middleware(
    request: Request,
    call_next
):
    request_id = str(uuid.uuid4())

    # FastAPI request对象中保存一份
    request.state.request_id = request_id

    # ContextVar中保存一份
    token = set_request_id(
        request_id
    )

    try:
        start_time = time.perf_counter()

        response = await call_next(request)

        elapsed = time.perf_counter() - start_time

        response.headers["X-Request-Id"] = request_id

        logger.info(
            "HTTP 请求完成 | "
            "method=%s | path=%s | "
            "status=%s | time=%.3fs",
            request.method,
            request.url.path,
            response.status_code,
            elapsed
        )

        return response
    finally:
        reset_request_id(token)

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):

    request_id = getattr(
        request.state,
        "request_id",
        "-"
    )

    logger.error(
        "未处理异常 | request_id=%s | "
        "method=%s | path=%s",
        request_id,
        request.method,
        request.url.path,
        exc_info=(
            type(exc),
            exc,
            exc.__traceback__
        )
    )

    response = ApiResponse(
        code=1001,
        message="服务器内部错误",
        data=None
    )

    return JSONResponse(
        status_code=500,
        content=response.model_dump()
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):
    errors = []

    for error in exc.errors():

        field = ".".join(
            str(item)
            for item in error["loc"]
            if item != "body"
        )

        errors.append(
            {
                "field": field,
                "message": error["msg"],
                "type": error["type"]
            }
        )

        logger.warning(
            "请求参数校验失败 | errors=%s",
            errors
        )

        response = ApiResponse(
            code=2001,
            message="请求参数校验失败",
            data={
                "errors": errors
            }
        )

        return JSONResponse(
            status_code=422,
            content=response.model_dump()
        )

@app.exception_handler(AppException)
async def app_exception_handler(
    request: Request,
    exc: AppException
):
    request_id = getattr(
        request.state,
        "request_id",
        "-"
    )

    logger.error(
        "应用异常 | request_id=%s | "
        "method=%s | path=%s | "
        "code=%s | status=%s | message=%s",
        request_id,
        request.method,
        request.url.path,
        exc.code,
        exc.status_code,
        exc.message,
        exc_info=(
            type(exc),
            exc,
            exc.__traceback__
        )
    )

    response = ApiResponse(
        code=exc.code,
        message=exc.message,
        data=None
    )

    return JSONResponse(
        status_code=exc.status_code,
        content=response.model_dump()
    )

# 限定chatRequest里面一定要有 message
class chatRequest(BaseModel):

    session_id: str = Field(
        min_length=1,
        max_length=128
    )

    message: str = Field(
        min_length=1,
        max_length=2000
    )

    @field_validator(
        "session_id",
        "message",
        mode="before"
    )

    @classmethod
    def strip_text_fields(
        cls,
        value
    ):
        if isinstance(value, str):
            return value.strip()

        return value

# 网页get"/"时触发
@app.get("/")
def root():
    return {
        "message": "AgentHub is running!"
    }

# 网页post"/chat"时触发
@app.post("/chat")
def chat_api(request: chatRequest):

    # 1. 获取较早历史的摘要
    summary = get_summary(
        request.session_id
    )

    # 2. 获取最近 N 轮完整历史
    history = get_recent_history(
        session_id=request.session_id,
        max_turns=MAX_HISTORY_TURNS
    )

    logger.debug(
        "当前 Summary | session_id=%s | summary=%s",
        request.session_id,
        summary
    )

    logger.debug(
        "当前 Recent History | session_id=%s | history=%s",
        request.session_id,
        history
    )

    # 3. Summary + 最近历史 + 当前问题
    answer = chat_with_tools(
        message=request.message,
        history=history,
        summary=summary
    )

    # 4. 保存本轮用户消息
    add_message(
        session_id=request.session_id,
        role="user",
        content=request.message
    )

    # 5. 保存本轮最终回答
    add_message(
        session_id=request.session_id,
        role="assistant",
        content=answer
    )

    try:

        # 6. 当前轮结束后，检查有没有消息刚刚滑出窗口
        new_summary = update_summary_if_needed(
            session_id=request.session_id,
            max_turns=MAX_HISTORY_TURNS
        )

        logger.info(
            "Summary 更新成功 | session_id=%s",
            request.session_id
        )

    except Exception:
        logger.warning(
            "Summary 更新失败 | session_id=%s",
            request.session_id,
            exc_info=True
        )

    return ApiResponse(
        code=0,
        message="success",
        data={
            "session_id": request.session_id,
            "answer": answer
        }
    )

@app.get("/memory/{session_id}")
def get_memory(session_id: str):

    return {
        "session_id": session_id,
        "summary": get_summary(session_id),
        "recent_history": get_recent_history(session_id=session_id, max_turns=MAX_HISTORY_TURNS),
        "full_history": get_history(session_id=session_id)
    }

@app.delete("/memory/{session_id}")
def clear_memory(session_id: str):

    clear_session_memory(session_id)
    return {
        "session_id": session_id,
        "message": "会话记忆已清空"
    }

@app.get("/health")
def health():
    return ApiResponse(
        code=0,
        message="success",
        data={
        "status": "ok"
        }
    )



from fastapi import Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.conversation_service import (
    get_or_create_conversation
)

@app.post("/agents/{agent_id}/chat")
def chat_with_agent(
    agent_id: int,
    request: chatRequest,
    db: Session = Depends(get_db) # 这个参数不要由前端传，而是调用函数 `get_db` 自动生成
):
    """
    Agent对话接口
    路径参数 agent_id：要对话的智能体ID
    请求体 request：chatRequest，包含 session_id、用户消息 message
    db：数据库会话依赖注入
    """

    # 1. 获取/创建会话记录：agent_id + session_id 唯一标识会话
    # 内部会校验Agent是否存在，不存在直接抛404业务异常
    conversation = get_or_create_conversation(
        db=db,
        agent_id=agent_id,
        session_id=request.session_id
    )

    # 2. 构造内存层（向量库/Redis记忆）的会话key
    # 注意：这里用数据库conversation自增id作为记忆key，不是前端传来的session_id
    memory_session_id = (
        f"conversation:{conversation.id}"
    )

    # 3. 获取该会话的长文本摘要（用于RAG/长记忆压缩）
    summary = get_summary(
        memory_session_id
    )

    # 4. 获取最近N轮聊天历史（短期上下文）
    history = get_recent_history(
        memory_session_id,
        max_turns=MAX_HISTORY_TURNS
    )

    # 5. 调用带工具能力的LLM，传入用户消息、近期历史、长摘要，生成回复
    answer = chat_with_tools(
        message=request.message,
        history=history,
        summary=summary,
        system_prompt=conversation.agent.system_prompt
    )

    # 6. 把用户消息存入记忆存储
    add_message(
        memory_session_id,
        "user",
        request.message
    )

    # 7. 把助手回复存入记忆存储
    add_message(
        memory_session_id,
        "assistant",
        answer
    )

    # 8. 尝试更新会话摘要（长记忆压缩逻辑）
    # 摘要更新是次要逻辑，失败不阻断主流程，只打警告日志
    try:
        update_summary_if_needed(
            session_id=memory_session_id,
            max_turns=MAX_HISTORY_TURNS
        )
    except Exception:
        logger.warning(
            "会话摘要更新失败 | conversation_id=%s",
            conversation.id,
            exc_info=True
        )

    # 9. 返回标准结构
    return {
        "code": 0,
        "message": "success",
        "data": {
            "agent_id": agent_id,
            "conversation_id": conversation.id,
            "session_id": request.session_id,
            "answer": answer
        }
    }