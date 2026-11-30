from sqlalchemy import (
    create_engine,
    select,
)

from sqlalchemy.orm import Session

from app.database import Base
from app.message_service import save_conversation_turn
from app.models import (
    Agent,
    Conversation,
    Message,
    User,
)


def test_save_conversation_turn():
    """
    单元测试：校验 save_conversation_turn 是否能够正常保存一轮对话消息
    """
    # 创建内存SQLite数据库引擎，数据驻留在内存，测试结束自动销毁
    engine = create_engine(
        "sqlite:///:memory:"
    )

    # 根据所有继承Base的ORM模型，在内存数据库中创建数据表
    Base.metadata.create_all(engine)

    # 创建数据库会话，with代码块结束后自动关闭会话
    with Session(engine) as db:
        # 构造测试用户ORM对象，此时仅在内存，未写入数据库
        user = User(
            email="message-service@example.com",
            name="Message Service Test",
        )

        # 构造智能体对象，归属上面创建的用户
        agent = Agent(
            name="Customer Support",
            system_prompt="你是客服助手。",
            owner=user,
        )

        # 构造会话对象，绑定对应的智能体
        conversation = Conversation(
            session_id="message-service-test",
            agent=agent,
        )

        # 将用户、智能体、会话对象加入会话追踪列表
        db.add(user)
        db.add(agent)
        db.add(conversation)
        # 提交事务，写入数据库，生成自增主键id
        db.commit()

        # 调用待测试函数，保存一轮对话：用户消息 + 助手消息
        save_conversation_turn(
            db=db,
            conversation_id=conversation.id,
            user_content="公司的退款规则是什么？",
            assistant_content="支持七天无理由退款。",
        )

        # 构造查询语句：查询当前会话下全部消息，按id升序排列
        messages = db.scalars(
            select(Message)
            .where(
                Message.conversation_id
                == conversation.id
            )
            .order_by(Message.id)
        ).all()

        # 断言：一共存入2条消息（user、assistant各一条）
        assert len(messages) == 2

        # 断言：第一条消息角色为user，内容匹配用户提问
        assert messages[0].role == "user"
        assert (
            messages[0].content
            == "公司的退款规则是什么？"
        )

        # 断言：第二条消息角色为assistant，内容匹配助手回复
        assert messages[1].role == "assistant"
        assert (
            messages[1].content
            == "支持七天无理由退款。"
        )
