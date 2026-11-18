from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.database import Base
from app.models import Agent, User
from app.conversation_service import (
    get_or_create_conversation
)


def test_get_or_create_conversation_reuses_existing():

    # 创建 Session 需要
    engine = create_engine(
        "sqlite:///:memory:"
    )
    Base.metadata.create_all(engine)

    with Session(engine) as db:

        user = User(
            email="owner@example.com",
            name="Owner"
        )

        agent = Agent(
            name="Support",
            system_prompt="你是客服。",
            owner=user
        )

        db.add(user)
        db.add(agent)
        db.commit()
        db.refresh(agent)

        first = get_or_create_conversation(
            db=db,
            agent_id=agent.id,
            session_id="session-001"
        )

        second = get_or_create_conversation(
            db=db,
            agent_id=agent.id,
            session_id="session-001"
        )

        assert first.id == second.id


def test_same_session_id_is_isolated_between_agents():

    engine = create_engine(
        "sqlite:///:memory:"
    )

    Base.metadata.create_all(engine)

    with Session(engine) as db:

        user = User(
            email="owner@example.com",
            name="Owner"
        )

        agent_a = Agent(
            name="Agent A",
            system_prompt="A",
            owner=user
        )

        agent_b = Agent(
            name="Agent B",
            system_prompt="B",
            owner=user
        )

        db.add_all([
            user,
            agent_a,
            agent_b
        ])

        db.commit()

        conversation_a = (
            get_or_create_conversation(
                db,
                agent_a.id,
                "same-session"
            )
        )

        conversation_b = (
            get_or_create_conversation(
                db,
                agent_b.id,
                "same-session"
            )
        )

        assert conversation_a.id != conversation_b.id
