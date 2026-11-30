from types import SimpleNamespace

import app.llm as llm
import app.main as main


def test_chat_with_tools_combines_base_and_agent_prompt(monkeypatch):
    """
    测试目标：
    llm.chat_with_tools 内部会自动拼接【平台基础提示词】+【Agent自定义system_prompt】
    传给大模型的 system message 里面两者都要存在。

    monkeypatch：
    pytest 内置工具，用来 mock / 替换函数，避免调用真实 LLM。
    """

    # 可变字典，用来捕获mock函数收到的入参，内部函数可以修改它
    captured = {}

    def fake_create(**kwargs):
        """
        mock OpenAI SDK 的 chat.completions.create 函数。
        """
        # 把传给 LLM 的完整 messages 保存下来，后续断言检查system prompt
        captured["messages"] = kwargs["messages"]

        # 模拟OpenAI返回结构，SimpleNamespace支持用 . 访问属性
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

    # 将真实的LLM请求函数替换为fake_create，拦截真实网络请求
    monkeypatch.setattr(
        llm.client.chat.completions,
        "create",
        fake_create
    )

    # 调用待测试函数，传入Agent自定义角色提示词
    answer = llm.chat_with_tools(
        message="你好",
        history=[],
        summary="",
        system_prompt=(
            "你是海盗船长，"
            "称呼用户为水手。"
        )
    )

    # 断言：函数返回mock写死的答案
    assert answer == "测试回答"

    # 获取发送给LLM的第一条system消息内容
    system_content = captured["messages"][0]["content"]

    # 断言1：平台内置基础提示词存在
    assert "AgentHub 企业智能助手" in system_content

    # 断言2：Agent自定义的system_prompt被拼接进去
    assert "你是海盗船长" in system_content


def test_agent_chat_passes_agent_system_prompt(monkeypatch):
    """
    测试目标：
    上层 chat_with_agent（接口业务函数）
    能够正确从 Agent 配置中取出 system_prompt，
    并原样传给 chat_with_tools。

    这个测试只检查 system_prompt 的透传链路。
    数据库、Redis、摘要、LLM 等其他依赖全部 mock，
    避免其他模块影响当前测试。
    """

    # 构造假的Conversation对象，模拟真实代码 conversation.agent.system_prompt 的访问结构
    conversation = SimpleNamespace(
        id=123,
        agent=SimpleNamespace(
            system_prompt="你是专业售后客服。"
        )
    )

    # --------------------------------------------------
    # mock 1：获取或创建会话
    # 不访问PostgreSQL，无论入参是什么，直接返回上面构造的假conversation
    # --------------------------------------------------
    monkeypatch.setattr(
        main,
        "get_or_create_conversation",
        lambda **kwargs: conversation
    )

    # --------------------------------------------------
    # mock 2：Redis读取摘要
    # 当前测试不关心摘要，固定返回空字符串
    # --------------------------------------------------
    monkeypatch.setattr(
        main,
        "get_summary",
        lambda session_id: ""
    )

    # --------------------------------------------------
    # mock 3：Redis读取最近历史
    # 当前测试不关心历史，固定返回空列表
    # --------------------------------------------------
    monkeypatch.setattr(
        main,
        "get_recent_history",
        lambda *args, **kwargs: []
    )

    # 捕获 chat_with_tools 收到的system_prompt
    captured = {}

    def fake_chat_with_tools(**kwargs):
        """
        mock 自己封装的 chat_with_tools
        不调用真实LLM，只记录传入的system_prompt
        """
        captured["system_prompt"] = kwargs["system_prompt"]
        return "测试回复"

    # --------------------------------------------------
    # mock 4：替换真实的chat_with_tools
    # --------------------------------------------------
    monkeypatch.setattr(
        main,
        "chat_with_tools",
        fake_chat_with_tools
    )

    # --------------------------------------------------
    # mock 5：PostgreSQL消息持久化
    # 本测试只验证参数透传，存库逻辑已经单独测试过，这里跳过
    # --------------------------------------------------
    monkeypatch.setattr(
        main,
        "save_conversation_turn",
        lambda *args, **kwargs: None
    )

    # --------------------------------------------------
    # mock 6：Redis写入消息
    # 当前测试不关心缓存写入，空实现跳过
    # --------------------------------------------------
    monkeypatch.setattr(
        main,
        "add_message",
        lambda *args, **kwargs: None
    )

    # --------------------------------------------------
    # mock 7：Redis会话摘要更新
    # 当前测试不关心摘要更新逻辑，空实现跳过
    # --------------------------------------------------
    monkeypatch.setattr(
        main,
        "update_summary_if_needed",
        lambda *args, **kwargs: None
    )

    # 构造接口请求体
    request = main.chatRequest(
        session_id="test-session",
        message="你好"
    )

    # 直接调用业务函数 chat_with_agent
    # 不是走HTTP请求，Depends不会自动注入db；db逻辑已经mock，传object()占位
    result = main.chat_with_agent(
        agent_id=1,
        request=request,
        db=object()
    )

    # 断言1：Agent里的system_prompt成功透传给chat_with_tools
    assert (
        captured["system_prompt"]
        == "你是专业售后客服。"
    )

    # 断言2：接口返回mock的回答
    assert (
        result["data"]["answer"]
        == "测试回复"
    )
