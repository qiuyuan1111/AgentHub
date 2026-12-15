from sqlalchemy import create_engine
from sqlalchemy.orm import Session

# 导入业务模块：封装了会话内存整套逻辑（读Redis、兜底PG、回填缓存等）
import app.conversation_memory_service as service

from app.database import Base
from app.models import (
    Agent,
    Conversation,
    Message,
    User,
)


def test_fallback_to_postgresql_when_redis_history_empty(
    monkeypatch
):
    # 创建内存 SQLite 引擎，测试隔离，不使用真实 PostgreSQL
    engine = create_engine(
        "sqlite:///:memory:"
    )

    # 在内存库中创建全部数据表
    Base.metadata.create_all(engine)

    with Session(engine) as db:
        # 构造测试基础数据：用户、Agent、会话
        user = User(
            email="memory-fallback@example.com",
            name="Memory Test",
        )

        agent = Agent(
            name="Support",
            system_prompt="你是客服。",
            owner=user,
        )

        conversation = Conversation(
            session_id="fallback-test",
            agent=agent,
        )

        db.add_all([
            user,
            agent,
            conversation,
        ])

        db.commit()

        # 预先向数据库写入一轮对话消息（user + assistant）
        # 这是兜底分支要读取的数据源
        db.add_all([
            Message(
                conversation_id=conversation.id,
                role="user",
                content="我叫小明",
            ),
            Message(
                conversation_id=conversation.id,
                role="assistant",
                content="好的，小明。",
            ),
        ])

        db.commit()

        # ========== Mock 1：模拟 Redis 里的摘要为空 ==========
        # get_summary：从 Redis 获取会话摘要，这里返回空字符串
        monkeypatch.setattr(
            service,
            "get_summary",
            lambda session_id: "",
        )

        # ========== Mock 2：模拟 Redis 消息缓存不命中 ==========
        # get_recent_history：原本从 Redis 拿历史，这里固定返回空列表 []
        # 触发兜底逻辑：去 PostgreSQL 加载历史
        monkeypatch.setattr(
            service,
            "get_recent_history",
            lambda *args, **kwargs: [],
        )

        # ========== Mock 3：捕获回填 Redis 的消息 ==========
        # restored_messages 用来收集从 PG 读出后、调用 add_message 写回缓存的数据
        restored_messages = []

        def fake_add_message(
            session_id,
            role,
            content,
        ):
            # 把准备回填 Redis 的消息存入列表，用于后续断言校验
            restored_messages.append(
                {
                    "session_id": session_id,
                    "role": role,
                    "content": content,
                }
            )

        # 替换 service 模块里的 add_message，拦截回填动作
        monkeypatch.setattr(
            service,
            "add_message",
            fake_add_message,
        )

        # ========== 调用主入口函数 load_conversation_context ==========
        # 流程预期：
        # 1. 尝试读 Redis summary → ""
        # 2. 尝试读 Redis history → []，缓存不命中
        # 3. 进入 PG 兜底，拿到预先存入的两条消息
        # 4. 拿到消息后调用 add_message，把两条消息回填 Redis
        summary, history = (
            service.load_conversation_context(
                db=db,
                conversation_id=conversation.id,
                memory_session_id="conversation:1",
                max_turns=5,
            )
        )

        # 断言：摘要和我们 mock 的结果一致，为空
        assert summary == ""

        # 断言：返回的对话历史，是从 PostgreSQL 兜底加载出来的内容
        assert history == [
            {
                "role": "user",
                "content": "我叫小明",
            },
            {
                "role": "assistant",
                "content": "好的，小明。",
            },
        ]

        # 断言：从 PostgreSQL 恢复出来的两条消息，都执行了 Redis 回填
        assert len(restored_messages) == 2

def test_use_redis_history_when_available(
    monkeypatch
):
    redis_history = [
        {
            "role": "user",
            "content": "你好",
        },
        {
            "role": "assistant",
            "content": "你好呀",
        },
    ]

    monkeypatch.setattr(
        service,
        "get_summary",
        lambda session_id: "测试摘要",
    )

    monkeypatch.setattr(
        service,
        "get_recent_history",
        lambda *args, **kwargs: redis_history,
    )

    # 因为 Redis 已经有 history，
    # 理论上根本不会访问 db。
    #
    # 所以 db 可以直接用 object()。
    summary, history = (
        service.load_conversation_context(
            db=object(),
            conversation_id=123,
            memory_session_id="conversation:123",
            max_turns=5,
        )
    )

    assert summary == "测试摘要"
    assert history == redis_history