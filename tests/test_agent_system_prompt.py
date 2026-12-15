from types import SimpleNamespace

import app.llm as llm
import app.main as main


def test_chat_with_tools_combines_base_and_agent_prompt(monkeypatch):
    """
    测试目标：
    llm.chat_with_tools 内部会自动拼接
    【平台基础提示词】+【Agent 自定义 system_prompt】。

    传给大模型的 system message 里面两者都必须存在。

    monkeypatch：
    pytest 内置工具，用来 mock / 替换函数，
    避免测试时调用真实 LLM。
    """

    # 可变字典，用来捕获 mock 函数收到的参数。
    captured = {}

    def fake_create(**kwargs):
        """
        mock OpenAI SDK 的 chat.completions.create 函数。
        """

        # 保存真正准备发送给 LLM 的 messages，
        # 后面用于检查 system prompt。
        captured["messages"] = kwargs["messages"]

        # 模拟 OpenAI / DeepSeek 的返回结构。
        # SimpleNamespace 支持使用 .属性 的方式访问。
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="测试回答",
                        tool_calls=None
                    )
                )
            ]
        )

    # 将真实 LLM 网络请求替换成 fake_create。
    monkeypatch.setattr(
        llm.client.chat.completions,
        "create",
        fake_create
    )

    # 调用待测试函数，
    # 同时传入当前 Agent 自己的 system_prompt。
    answer = llm.chat_with_tools(
        message="你好",
        history=[],
        summary="",
        system_prompt=(
            "你是海盗船长，"
            "称呼用户为水手。"
        )
    )

    # 断言：
    # 函数最终返回 mock 写死的回答。
    assert answer == "测试回答"

    # 获取发送给 LLM 的第一条 system message。
    system_content = captured["messages"][0]["content"]

    # 断言 1：
    # AgentHub 平台自己的基础规则仍然存在。
    assert "AgentHub 企业智能助手" in system_content

    # 断言 2：
    # 当前 Agent 自己的 system_prompt 也被拼接进去了。
    assert "你是海盗船长" in system_content


def test_agent_chat_passes_agent_system_prompt(monkeypatch):
    """
    测试目标：

    上层 chat_with_agent（接口业务函数）
    能够正确从 Agent 配置中读取 system_prompt，
    并原样传递给 chat_with_tools。

    当前测试只负责检查 system_prompt 的透传链路。

    Conversation 获取、上下文恢复、PostgreSQL 消息保存、
    Redis 写入、摘要更新、LLM 调用等其他功能全部 mock，
    避免其他模块影响这个测试。
    """

    # --------------------------------------------------
    # 构造假的 Conversation 对象
    #
    # 模拟真实代码：
    #
    # conversation.agent.system_prompt
    # --------------------------------------------------
    conversation = SimpleNamespace(
        id=123,
        agent=SimpleNamespace(
            system_prompt="你是专业售后客服。"
        )
    )

    # --------------------------------------------------
    # mock 1：
    # 获取 / 创建 Conversation
    #
    # 不真正访问 PostgreSQL。
    # 无论传入什么参数，都返回上面的假 conversation。
    # --------------------------------------------------
    monkeypatch.setattr(
        main,
        "get_or_create_conversation",
        lambda **kwargs: conversation
    )

    # --------------------------------------------------
    # mock 2：
    # 加载 Conversation 上下文
    #
    # 新版本 chat_with_agent 已经不再直接调用：
    #
    # get_summary()
    # get_recent_history()
    #
    # 而是统一调用：
    #
    # load_conversation_context()
    #
    # 它的返回值是：
    #
    # (summary, history)
    #
    # 当前测试不关心历史和摘要，
    # 所以返回：
    #
    # summary = ""
    # history = []
    # --------------------------------------------------
    monkeypatch.setattr(
        main,
        "load_conversation_context",
        lambda **kwargs: ("", [])
    )

    # --------------------------------------------------
    # 捕获 chat_with_tools 收到的 system_prompt
    # --------------------------------------------------
    captured = {}

    def fake_chat_with_tools(**kwargs):
        """
        mock 我们自己封装的 chat_with_tools。

        不调用真实 LLM，
        只记录传进去的 system_prompt。
        """

        captured["system_prompt"] = kwargs["system_prompt"]

        return "测试回复"

    # --------------------------------------------------
    # mock 3：
    # 替换真正的 Agent / LLM 调用。
    # --------------------------------------------------
    monkeypatch.setattr(
        main,
        "chat_with_tools",
        fake_chat_with_tools
    )

    # --------------------------------------------------
    # mock 4：
    # PostgreSQL Message 持久化
    #
    # 真实代码：
    #
    # save_conversation_turn(...)
    #
    # 内部会执行：
    #
    # db.add_all(...)
    # db.commit()
    #
    # 当前测试不测试消息持久化，
    # 所以直接 mock 掉。
    #
    # 消息持久化由 test_message_service.py 单独测试。
    # --------------------------------------------------
    monkeypatch.setattr(
        main,
        "save_conversation_turn",
        lambda *args, **kwargs: None
    )

    # --------------------------------------------------
    # mock 5：
    # Redis 写入消息
    #
    # 当前测试不关心 Redis，
    # 所以什么都不做。
    # --------------------------------------------------
    monkeypatch.setattr(
        main,
        "add_message",
        lambda *args, **kwargs: None
    )

    # --------------------------------------------------
    # mock 6：
    # Redis Summary 更新
    #
    # 当前测试不关心摘要更新逻辑，
    # 所以什么都不做。
    # --------------------------------------------------
    monkeypatch.setattr(
        main,
        "update_summary_if_needed",
        lambda *args, **kwargs: None
    )

    # --------------------------------------------------
    # 构造接口请求体
    # --------------------------------------------------
    request = main.chatRequest(
        session_id="test-session",
        message="你好"
    )

    # --------------------------------------------------
    # 直接调用业务函数 chat_with_agent
    #
    # 注意：
    #
    # 这里不是通过 FastAPI HTTP 请求调用，
    # 因此 Depends(get_db) 不会自动执行。
    #
    # 当前所有真实数据库逻辑都已经被 mock，
    # 所以这里可以继续使用 object() 作为 db 占位对象。
    # --------------------------------------------------
    result = main.chat_with_agent(
        agent_id=1,
        request=request,
        db=object()
    )

    # --------------------------------------------------
    # 断言 1：
    # Agent 中的 system_prompt
    # 被正确传递给 chat_with_tools。
    # --------------------------------------------------
    assert (
        captured["system_prompt"]
        == "你是专业售后客服。"
    )

    # --------------------------------------------------
    # 断言 2：
    # 接口返回的是 fake_chat_with_tools 的测试回复。
    # --------------------------------------------------
    assert (
        result["data"]["answer"]
        == "测试回复"
    )