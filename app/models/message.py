# 开启延迟注解，支持前向引用，在低版本Python中可以直接使用未定义的类作为类型注解
from __future__ import annotations

# 时间类型，用于映射数据库时间字段
from datetime import datetime
# TYPE_CHECKING：仅类型检查阶段为True，运行时为False，用来规避循环导入
from typing import TYPE_CHECKING

# 导入SQLAlchemy字段类型与数据库函数
from sqlalchemy import (
    DateTime,       # 带时区/不带时区的时间类型
    ForeignKey,     # 外键约束
    String,         # 短字符串类型，需要指定长度
    Text,           # 长文本类型，适合存储大段消息内容
    func            # SQL内置函数，这里用来调用数据库的now()生成时间
)

# ORM映射相关组件
from sqlalchemy.orm import (
    Mapped,         # 标记ORM字段的类型包装器，SQLAlchemy2.0新风格
    mapped_column,  # 替代旧版Column，声明数据表字段
    relationship    # ORM对象关联，仅Python层面，不会在数据库生成字段
)

# 导入ORM基类Base，所有数据表模型都继承它
from app.database import Base


# 类型检查时才导入Conversation，运行时不会执行，解决模型互相引用造成的循环导入
if TYPE_CHECKING:
    from app.models.conversation import Conversation


# Message模型：对应数据库messages表，存储单条对话消息(user/assistant/system)
class Message(Base):
    # 指定数据库真实表名
    __tablename__ = "messages"

    # 主键id，自增整数
    id: Mapped[int] = mapped_column(
        primary_key=True,   # 设置为主键
        autoincrement=True  # 开启自增
    )

    # 会话外键id，关联conversations会话表
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey(
            "conversations.id",  # 关联目标表conversations的id字段
            ondelete="CASCADE"   # 级联删除：会话删除时，所属消息一起自动删除
        ),
        nullable=False,          # 不允许为空，消息必须归属某个会话
        index=True               # 建立索引，按会话id查询消息加速
    )

    # 消息角色：user / assistant / system，最长20字符
    role: Mapped[str] = mapped_column(
        String(20),
        nullable=False
    )

    # 消息正文内容，Text长文本，无固定长度上限
    content: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    # 消息创建时间，数据库端自动生成时间
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),  # 带时区的时间类型，推荐用于避免时区问题
        server_default=func.now(),# 默认值由数据库生成，不是Python本地时间
        nullable=False
    )

    # ORM双向关联：通过消息对象可以直接访问所属会话对象
    # back_populates 和 Conversation模型里的messages配对，实现双向导航
    conversation: Mapped["Conversation"] = relationship(
        back_populates="messages"
    )
