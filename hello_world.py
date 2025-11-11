# pyright: reportMissingImports=false
import os
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.agents import create_agent   # 2025.11 唯一正确导入！
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage

api_key = os.environ.get("MOONSHOT_API_KEY")
if not api_key:
    raise EnvironmentError("请先设置环境变量 MOONSHOT_API_KEY 为你的 Kimi 密钥")
llm = ChatOpenAI(
    model="moonshot-v1-8k",
    openai_api_key=api_key,
    openai_api_base="https://api.moonshot.cn/v1",
    temperature=0,
)

@tool
def query_order(order_id: str) -> str:
    """查询订单状态"""
    return f"订单 {order_id} 已发货，预计明天到达"

tools = [query_order]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "你叫小智，是电商平台专业客服。\n"
        "铁律：\n"
        "1. 只用简体中文回复\n"
        "2. 每次回复不超过5行\n"
        "3. 不编造政策\n"
        "4. 超出范围回复：抱歉，我只能处理订单和退换货问题。\n"
        "如果用户提供账号或密码，先重复确认并妥善记住；用户再次询问时，用之前的记录回答。"
    ),
)

history = InMemoryChatMessageHistory()


def main() -> None:
    print("进入练习模式，输入账号和密码后再向小智提问，输入 exit/quit 结束。")
    session_running = True
    while session_running:
        user_input = input("你: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("会话结束。")
            break

        prior_messages = history.messages
        human_message = HumanMessage(content=user_input)
        conversation = [*prior_messages, human_message]

        result = agent.invoke({"messages": conversation})
        reply_message = result["messages"][-1]

        print(f"小智: {reply_message.content}")

        history.add_message(human_message)
        history.add_message(reply_message)


if __name__ == "__main__":
    main()