from sqlalchemy.orm import Session

from app.exceptions import AppException
from app.models import Message


def save_conversation_turn(
    db: Session,
    conversation_id: int,
    user_content: str,
    assistant_content: str,
) -> tuple[Message, Message]:
    """
    保存一轮对话消息（用户消息 + 助手消息），在同一个事务中写入
    :param db: SQLAlchemy 数据库会话
    :param conversation_id: 所属会话id
    :param user_content: 用户输入内容
    :param assistant_content: 助手回复内容
    :return: 持久化后的用户消息对象、助手消息对象
    """
    # 构造用户消息ORM对象，此时仅存在于内存，尚未写入数据库
    user_message = Message(
        conversation_id=conversation_id,
        role="user",
        content=user_content,
    )

    # 构造助手消息ORM对象，此时仅存在于内存，尚未写入数据库
    assistant_message = Message(
        conversation_id=conversation_id,
        role="assistant",
        content=assistant_content,
    )

    # 将两条消息批量加入会话追踪列表，标记为待新增
    db.add_all([
        user_message,
        assistant_message,
    ])

    try:
        # 提交事务，执行真实SQL写入数据库
        db.commit()

    except Exception as exc:
        # commit 抛出异常后，事务中断，必须执行回滚，否则Session无法继续正常使用
        db.rollback()

        # 抛出自定义业务异常，from exc 保留原始异常堆栈信息
        raise AppException(
            code=5002,
            message="会话消息保存失败",
            status_code=500,
        ) from exc

    # 提交成功，返回两条已经持久化完成的消息对象
    return user_message, assistant_message
