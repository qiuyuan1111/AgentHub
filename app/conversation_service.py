from sqlalchemy import select
from sqlalchemy.orm import Session

from app.exceptions import AppException
from app.models import Conversation, Agent

def get_or_create_conversation(
    db: Session,
    agent_id: int,
    session_id: str
) -> Conversation:

    # 1. Agent 必须真实存在,否则后面创建 Conversation 会报错
    agent = db.get(Agent, agent_id)

    if agent is None:
        raise AppException(
            code=5001,
            message="Agent 不存在",
            status_code=404
        )

    # 2. 查找 Conversation
    conversation = db.scalar(
        select(Conversation).where(
            Conversation.agent_id == agent_id,
            Conversation.session_id == session_id
        )
    )

    # 已经存在就直接复用
    if conversation is not None:
        return conversation

    # 3. 第一次聊天，创建 Conversation
    conversation = Conversation(
        agent_id=agent_id,
        session_id=session_id
    )

    db.add(conversation)
    db.commit()
    db.refresh(conversation)

    return conversation