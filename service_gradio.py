# 售后客服助手骨架（下午拼工具 1 查订单用）
# 用法：把这个文件放进 ai-vision 文件夹，改名成 service_agent.py 再动手
# 骨架照 agent8_rag.py 的样子搭好了，你下午只填第 2 区 get_order 的 TODO

# ============ 1. 进货区 import ============
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode
from datetime import date #从里面取出date
import chromadb
import gradio as gr 
from fan_data import ORDERS, TICKETS
# ===== 备块：把《售后政策》7 条切成 7 块 =====
chunks = [
    "第1条 保修：整机保修12个月，自签收日起算。",
    "第2条 退换货：7天无理由退货、15天换货，均需包装配件齐全。",
    "第3条 维修收费：保修期内非人为损坏免费维修；人为损坏（进水、摔坏、私拆）收费维修。",
    "第4条 维修响应：报修后48小时内给出检测结果。",
    "第5条 过保维修：超出保修期收取零件费+人工费，先报价、顾客同意后再修。",
    "第6条 凭证缺失：无订单号、无购买记录时先查账本核对，核对不上转人工。",
    "第7条 转人工：置信度低或涉及退款金额时，提示转人工复核，不直接承诺退款。",
]

# ===== 建库、存块 =====
client = chromadb.Client()
collection = client.create_collection("service_policy")
collection.add(documents=chunks, ids=["p1", "p2", "p3", "p4", "p5", "p6", "p7"])#坐标库里找坐标 add存了两样原文给模型读，坐标 留个检索比距离


# ============ 2. 工具区（今天下午就拼这一个） ============
@tool
def get_order(order_id: str) -> str:
    """查订单：顾客报订单号问这单的情况时用这个工具，参数是订单号，比如 F002。"""
    # TODO 下午你来填，照 get_screw_length 的思路，三步：
    # 1. for order in ORDERS: —— 一单一单翻账本
    # 2. if order["订单号"] == order_id: —— 对上号了就 return 一段话：
    #    把顾客、型号、签收日期、状态拼进去报给顾客
    # 3. 整个 for 翻完都没对上，return "没有这个订单" —— 查不到不许编
    for order in ORDERS:
        if order["订单号"] == order_id:
            return f"订单{order_id}: 顾客{order['顾客']},型号{order['型号']},签收日期{order['签收日期']},状态{order['状态']}"
    return "没有这个订单"

@tool
def check_warranty(order_id: str) -> str:#查保修
    """查保修期：顾客报订单号问还在不在保修期时用这个工具，参数是订单号，比如 F002。"""
    for order in ORDERS:#兜底站是for，第一单对不上就直接没有了，走人，会误报 翻账本
        if order["订单号"] == order_id: #对号
            if order["状态"] != "已签收": #栏未签收
                return f"订单{order_id}还没签收，保修还没起算"
            START = date.fromisoformat(order["签收日期"])#按标准格式读进来，记住即可 变日期
            END = START.replace(year=START.year + 1)#replace 换零件，年份加一年
            if date.today() <= END: #比今天
                return f"订单{order_id}：签收{START}，保修到期{END}，还在保修期内"
            return f"订单{order_id}：签收{START}，保修到期{END}，已经过保"
    return "没有这个订单"#兜底

@tool
def search_policy(question: str)->str:
    """查售后政策原文:问退货、换货、保修、维修收费等政策问题用这个工具,参考是问题原文"""
    result = collection.query(query_texts=[question],n_results=7)
    return "\n".join(result["documents"][0])#串成一段模型，retur 个模型

tools = [get_order,check_warranty,search_policy]
# ============ 3. 模型区 ============
llm = ChatOpenAI(
    model="deepseek-chat",
    base_url="https://api.deepseek.com",
    api_key="把你的key粘贴到这里",
)
llm_with_tools = llm.bind_tools(tools)


# ============ 4. 节点和分流（照 agent8 原样，不用改） ============
def chatbot(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

def route(state: MessagesState):
    last = state["messages"][-1]
    if last.tool_calls:
        return "tools"
    return END

builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", route)
builder.add_edge("tools", "chatbot")
graph = builder.compile()

# ============ 5. 开聊（先用命令行版跑通工具，Gradio 后面再包） ============
messages = [SystemMessage(content="你是电风扇店的售后客服助手。顾客问订单情况时，先用 get_order 查账本再回答，只照账本说话，查不到就直说没有这个订单，不许编,引用售后政策时，必须写明依据第几条，例如'依据第 3 条'；只给结论、不写条号不算答完。。")]

def chat(user_input,history):#约定函数
    global messages#改用本子打招呼
    messages.append(HumanMessage(content=user_input))       
    result = graph.invoke({"messages":messages})
    messages = result["messages"]
    return messages[-1].content

demo = gr.ChatInterface(fn=chat,title="售后助手")

if __name__=="__main__":
    demo.launch(server_name="0.0.0.0",server_port=7860)
        



