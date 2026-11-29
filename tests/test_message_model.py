# 导入SQLAlchemy核心工具：创建数据库引擎、构造select查询语句
from sqlalchemy import (
    create_engine,
    select
)
# 导入ORM会话Session，用来和数据库交互（增删改查、事务提交）
from sqlalchemy.orm import Session

# 导入全局ORM基类Base，包含所有模型的表元信息
from app.database import Base
# 导入需要用到的数据库模型：用户、智能体、会话、消息
from app.models import (
    Agent,
    Conversation,
    Message,
    User
)


def test_conversation_can_have_messages():
    """
    单元测试：验证【会话Conversation可以正常关联多条消息Message】
    测试双向relationship、一对多关联、数据持久化、查询、导航属性是否生效
    使用内存sqlite数据库，测试结束数据自动销毁，不污染真实库
    """

    # 创建内存SQLite引擎：sqlite:///:memory: 数据存在内存，程序关闭就清空
    engine = create_engine(
        "sqlite:///:memory:"
    )

    # 根据Base里注册的所有模型，在内存库中一次性创建全部数据表
    Base.metadata.create_all(engine)

    # 开启会话上下文管理器，自动管理session，退出时自动关闭
    with Session(engine) as db:
        # 新建一个测试用户对象（ORM对象，此时还没入库）
        user = User(
            email="message-test@example.com",
            name="Message Test"
        )

        # 新建Agent智能体，绑定所属用户owner
        agent = Agent(
            name="Customer Support",
            system_prompt="你是客服助手。",
            owner=user
        )

        # 新建会话Conversation，绑定agent
        conversation = Conversation(
            session_id="message-test-session",
            agent=agent
        )

        # 新建用户消息：role=user，关联当前会话
        user_message = Message(
            role="user",
            content="你好",
            conversation=conversation
        )

        # 新建助手消息：role=assistant，同样关联这个会话
        assistant_message = Message(
            role="assistant",
            content="你好，有什么可以帮助你的？",
            conversation=conversation
        )

        # 把对象添加到session追踪队列（pending状态，还没写入数据库）
        db.add(user)
        db.add(agent)
        db.add(conversation)
        # add_all 批量添加多条消息
        db.add_all([
            user_message,
            assistant_message
        ])

        # 提交事务，SQLAlchemy执行INSERT语句，数据真正写入内存数据库
        db.commit()

        # 构造查询：查询Message表，过滤conversation_id等于当前会话id，按id升序排序
        # scalars()：只取模型对象，不返回元组；all()取出全部结果
        saved_messages = db.scalars(
            select(Message)
            .where(
                Message.conversation_id
                == conversation.id
            )
            .order_by(Message.id)
        ).all()

        # 断言：查询出来的消息数量必须是2条
        assert len(saved_messages) == 2

        # 断言第一条是用户消息
        assert saved_messages[0].role == "user"
        assert saved_messages[0].content == "你好"

        # 断言第二条是助手回复
        assert saved_messages[1].role == "assistant"

        # 断言：消息通过导航属性 .conversation 拿到的会话id和原会话一致，双向关联有效
        assert (
            saved_messages[0].conversation.id
            == conversation.id
        )

        # 断言：会话侧的导航属性 conversation.messages 列表长度=2
        # 验证 Conversation -> Message 的一对多反向导航正常生效
        assert len(conversation.messages) == 2
