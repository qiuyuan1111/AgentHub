from sqlalchemy import select
from sqlalchemy.orm import Session

from app.logger import get_logger
# memory 包封装 Redis 相关操作
# get_summary：读取 Redis 中保存的对话摘要
# get_recent_history：从 Redis 读取缓存的最近聊天历史
# add_message：向 Redis 追加一条消息（仅写缓存，不是持久化到 PG）
from app.memory import (
    add_message,
    get_recent_history,
    get_summary,
)
# Message：SQLAlchemy ORM 模型，对应 PostgreSQL 的 messages 表（持久化真值来源）
from app.models import Message


logger = get_logger(__name__)


def load_recent_history_from_db(
    db: Session,
    conversation_id: int,
    max_turns: int,
) -> list[dict]:
    """
    从 PostgreSQL 中读取最近 N 轮聊天记录。

    PostgreSQL 的 messages 表只保存：
    user + assistant

    所以一轮通常对应两条 Message。
    """

    # 一轮 = user + assistant 两条消息，最多读取 max_turns * 2 条
    messages = db.scalars(
        select(Message)
        # 限定属于同一个会话
        .where(
            Message.conversation_id
            == conversation_id
        )
        # 按 id 倒序，优先拿到最新消息
        .order_by(Message.id.desc())
        .limit(max_turns * 2)
    ).all()

    # 查询结果顺序：最新消息在前，LLM 需要时间正序，所以反转
    messages.reverse()

    # ORM 对象转为大模型接口要求的字典格式列表
    return [
        {
            "role": message.role,
            "content": message.content,
        }
        for message in messages
    ]


def load_conversation_context(
    db: Session,
    conversation_id: int,
    memory_session_id: str,
    max_turns: int,
) -> tuple[str, list[dict]]:
    """
    加载 Agent 对话上下文。

    优先：
        Redis（高速缓存，用来加快读取）

    Redis 没有最近历史时：
        PostgreSQL（持久化，唯一可信数据源 Source of Truth）
    """

    # ==================================================
    # 1. 尝试读取 Redis 中保存的对话摘要
    # ==================================================
    try:
        summary = get_summary(
            memory_session_id
        )

    except Exception:
        # Redis 摘要读取异常，只打警告，不阻断主流程，摘要置空降级
        logger.warning(
            "Redis Summary 读取失败 | "
            "conversation_id=%s",
            conversation_id,
            exc_info=True,
        )

        summary = ""

    # ==================================================
    # 2. 优先从 Redis 读取缓存的最近聊天历史
    # ==================================================
    # 标记 Redis 读取是否正常：区分“Redis挂了”和“Redis正常只是没有缓存”
    redis_history_read_success = True

    try:
        history = get_recent_history(
            session_id=memory_session_id,
            max_turns=max_turns,
        )

    except Exception:
        logger.warning(
            "Redis 最近历史读取失败 | "
            "conversation_id=%s",
            conversation_id,
            exc_info=True,
        )
        redis_history_read_success = False
        history = []

    # 缓存命中：Redis 拿到历史，直接返回，省去查数据库
    if history:
        return summary, history

    # ==================================================
    # 3. Redis 没有有效历史，走 PostgreSQL 兜底加载
    # ==================================================
    history = load_recent_history_from_db(
        db=db,
        conversation_id=conversation_id,
        max_turns=max_turns,
    )

    # 数据库也没有记录：全新空会话，直接返回
    if not history:
        return summary, []

    logger.info(
        "从 PostgreSQL 恢复会话历史 | "
        "conversation_id=%s | messages=%s",
        conversation_id,
        len(history),
    )

    # ==================================================
    # 4. 条件回填 Redis 缓存
    # 规则：Redis 刚才读取没有抛异常（只是 key 不存在）才回填
    # 如果 Redis 本身异常，不回填，避免在不稳定状态下写缓存
    # 这里 add_message 只是写 Redis 缓存；PG 的持久化是另外单独流程
    # ==================================================
    if redis_history_read_success:
        try:
            for message in history:
                add_message(
                    session_id=memory_session_id,
                    role=message["role"],
                    content=message["content"],
                )

            logger.info(
                "Redis 会话历史恢复完成 | "
                "conversation_id=%s",
                conversation_id,
            )

        except Exception:
            # 回填缓存失败不影响当前请求，历史已经从 PG 拿到可用
            logger.warning(
                "Redis 会话历史回填失败 | "
                "conversation_id=%s",
                conversation_id,
                exc_info=True,
            )

    # 返回摘要 + 按时间正序的消息列表，交给上层拼装 Prompt
    return summary, history

