from types import SimpleNamespace

import app.llm as llm
import app.main as main


def test_chat_with_tools_combines_base_and_agent_prompt(monkeypatch):
    """
    测试目标：
    llm.chat_with_tools 内部会自动拼接【平台基础提示词】+【Agent自定义system_prompt】
    传给大模型的 system message 里面两者都要存在
    monkeypatch：pytest内置工具，用来mock/替换函数，避免调用真实LLM
    """
    # 用来捕获 fake_create 收到的入参（字典是可变对象，内部函数可以往里写）
    captured = {}

    def fake_create(**kwargs):
        """mock OpenAI SDK 的 chat.completions.create 函数"""
        # 把传给LLM的完整messages保存到外层captured，后面断言用
        captured["messages"] = kwargs["messages"]
        # 模拟OpenAI返回结构，用SimpleNamespace实现 . 点属性访问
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

    # 把真实的 llm.client.chat.completions.create 替换成我们写的 fake_create
    monkeypatch.setattr(
        llm.client.chat.completions,
        "create",
        fake_create
    )

    # 调用待测试函数：传入Agent自己的角色提示词
    answer = llm.chat_with_tools(
        message="你好",
        history=[],
        summary="",
        system_prompt=(
            "你是海盗船长，"
            "称呼用户为水手。"
        )
    )

    # 断言：返回结果是mock写死的回答
    assert answer == "测试回答"

    # 取出传给LLM的第一条system消息内容
    system_content = captured["messages"][0]["content"]

    # 断言1：平台内置基础提示词还在
    assert "AgentHub 企业智能助手" in system_content
    # 断言2：Agent配置的角色提示词也被合并进去
    assert "你是海盗船长" in system_content


def test_agent_chat_passes_agent_system_prompt(monkeypatch):
    """
    测试目标：
    上层 chat_with_agent（接口业务函数）
    正确从agent配置取出system_prompt，原样向下透传给 chat_with_tools
    所有数据库、历史、摘要相关依赖全部mock，只测参数透传链路
    """
    # 构造假的会话对象，里面绑定agent和它的system_prompt
    conversation = SimpleNamespace(
        id=123,
        agent=SimpleNamespace(
            system_prompt="你是专业售后客服。"
        )
    )

    # mock：获取会话/agent，不管传什么参数，直接返回上面写死的假会话
    # **kwargs 吃掉所有关键字参数，兼容原函数调用签名
    monkeypatch.setattr(
        main,
        "get_or_create_conversation",
        lambda **kwargs: conversation
    )

    # mock：读取会话摘要，原函数只接收session_id，固定返回空字符串
    monkeypatch.setattr(main, "get_summary", lambda session_id: "")

    # mock：读取历史聊天记录，参数复杂，*args+**kwargs全包，返回空列表（无历史）
    monkeypatch.setattr(main, "get_recent_history", lambda *args, **kwargs: [])

    # 捕获传给chat_with_tools的system_prompt
    captured = {}

    def fake_chat_with_tools(**kwargs):
        """mock我们自己封装的chat_with_tools，捕获入参，不调用真实LLM"""
        captured["system_prompt"] = kwargs["system_prompt"]
        return "测试回复"

    # 替换main里的chat_with_tools
    monkeypatch.setattr(
        main,
        "chat_with_tools",
        fake_chat_with_tools
    )

    # mock：保存消息到数据库，啥也不做，返回None
    monkeypatch.setattr(main, "add_message", lambda *args, **kwargs: None)

    # mock：更新会话摘要，啥也不做，返回None
    monkeypatch.setattr(main, "update_summary_if_needed", lambda *args, **kwargs: None)

    # 构造接口请求入参
    request = main.chatRequest(
        session_id="test-session",
        message="你好"
    )

    # 直接调用业务函数 chat_with_agent
    # ⚠️ 重点：这里不是FastAPI路由，Depends不会自动注入db
    # object() 是占位对象，仅仅满足参数签名，不会被实际使用
    result = main.chat_with_agent(
        agent_id=1,
        request=request,
        db=object()
    )

    # 断言：透传下去的system_prompt和agent配置里的完全一致
    assert captured["system_prompt"] == "你是专业售后客服。"
    # 断言：返回体结构正确，answer是mock返回的文本
    assert result["data"]["answer"] == "测试回复"
