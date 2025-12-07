from langchain_openai.chat_models import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import Chroma
from pydantic import BaseModel, Field
from langchain.tools import BaseTool
from langchain.agents import create_react_agent, AgentExecutor
from pydantic import BaseModel, Field
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.callbacks import get_openai_callback
from langchain.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type, Optional, Any
from tqdm import tqdm
from langchain.callbacks.manager import CallbackManagerForToolRun
from openai import OpenAI
from pm4py.visualization.bpmn import visualizer as bpmn_visualizer
import re
from pm4py import read_xes, discover_process_tree_inductive, convert_to_bpmn, view_bpmn

def gpt_request(user_content, system_content, LL_MODEL="nvidia/llama-3.3-nemotron-super-49b-v1:free"):
    """Отправка запроса к OpenAI API через OpenRouter"""
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key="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",
    )
    messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content}
        ]

    response = client.chat.completions.create(
        model=LL_MODEL,
        messages=messages
    )
    return response.choices[0].message.content


def get_answer(user_input: str):
    """Основная функция генерации BPMN диаграммы"""

    # Системный промпт для модели
    system_content = '''Ты бизнес-аналитик.
    Ты описываешь бизнес-процессы и строишь по ним диаграммы BPMN (Business Process Model and Notation)'''

    # Шаблон для генерации описания процесса
    user_content = f'''Создай описание процесса согласно примеру ниже.
    Вот краткое описание процесса:
    {user_input}
    Вот пример описания процесса:
    <process>
    Process Name: Grant Application Processing
    Participants (Pools):
    Granty (Main Pool):
    Citizen (Collapsed Pool)
    Start Event: “Grant Application Submitted”
    Task: “Receive and Log Grant Application”
    Gateway: “Is Application Complete?”
    If Yes:
    Task: “Verify Application Documents”
    Tasl: “Check Financial Eligibility”
    Gateway: “Is Financial Eligibility Met?”
    If Yes:
    Task: “Approve Application”
    Task: “Notify Citizen of Approval”
    End Event: “Grant Approved and Citizen Notified”
    If No:
    Task: “Disapprove Application”
    Task: “Disapprove Application”
    Task “Notify Citizen of Disapproval”
    End Event: “Grant Disapproved and Citizen Notified”
    </process>
    Служебные слова Process Name, Task, и т.д. оставь на аглийском, а названия и текст в кавычках - на русском.
    '''

    # Первый запрос: получение структурированного описания процесса
    simple_process = gpt_request(user_content, system_content)

    # Второй запрос: генерация XES-лога
    user_content = f'''Создайте диаграмму в нотации BPMN 2.0 в формате XES описанного ниже процесса между <process> … </process>.
    {simple_process}

    Используй пример XES приведенный ниже:

    <example>
    <?xml version="1.0" encoding="UTF-8"?>
    <log xes.version="1.0" xes.features="nested-attributes" xmlns="http://www.xes-standard.org/">
        <extension name="Concept" prefix="concept" uri="http://www.xes-standard.org/concept.xesext"/>
        <extension name="Time" prefix="time" uri="http://www.xes-standard.org/time.xesext"/>
        <extension name="Organizational" prefix="org" uri="http://www.xes-standard.org/org.xesext"/>

        <global scope="trace">
            <string key="concept:name" value="name"/>
        </global>
        <global scope="event">
            <string key="concept:name" value="name"/>
            <date key="time:timestamp" value="timestamp"/>
            <string key="org:resource" value="resource"/>
        </global>

        <!-- Пример успешного заказа -->
        <trace>
            <string key="concept:name" value="Order_123"/>
            <event>
                <string key="concept:name" value="Create Order"/>
                <date key="time:timestamp" value="2023-10-01T09:15:00.000+02:00"/>
                <string key="org:resource" value="Customer"/>
            </event>
            <event>
                <string key="concept:name" value="Payment Received"/>
                <date key="time:timestamp" value="2023-10-01T10:30:00.000+02:00"/>
                <string key="org:resource" value="Payment Gateway"/>
            </event>
            <event>
                <string key="concept:name" value="Confirm Order"/>
                <date key="time:timestamp" value="2023-10-01T11:45:00.000+02:00"/>
                <string key="org:resource" value="Manager"/>
            </event>
            <event>
                <string key="concept:name" value="Deliver Items"/>
                <date key="time:timestamp" value="2023-10-02T14:20:00.000+02:00"/>
                <string key="org:resource" value="Courier"/>
            </event>
            <event>
                <string key="concept:name" value="Close Order"/>
                <date key="time:timestamp" value="2023-10-03T09:00:00.000+02:00"/>
                <string key="org:resource" value="System"/>
            </event>
        </trace>

        <!-- Пример отмененного заказа (неудачная оплата) -->
        <trace>
            <string key="concept:name" value="Order_456"/>
            <event>
                <string key="concept:name" value="Create Order"/>
                <date key="time:timestamp" value="2023-10-02T12:05:00.000+02:00"/>
                <string key="org:resource" value="Customer"/>
            </event>
            <event>
                <string key="concept:name" value="Payment Failed"/>
                <date key="time:timestamp" value="2023-10-02T12:30:00.000+02:00"/>
                <string key="org:resource" value="Payment Gateway"/>
            </event>
            <event>
                <string key="concept:name" value="Cancel Order"/>
                <date key="time:timestamp" value="2023-10-02T13:15:00.000+02:00"/>
                <string key="org:resource" value="System"/>
            </event>
        </trace>
    <!-- Пример заказа с возвратом -->
        <trace>
            <string key="concept:name" value="Order_789"/>
            <event>
                <string key="concept:name" value="Create Order"/>
                <date key="time:timestamp" value="2023-10-03T15:20:00.000+02:00"/>
                <string key="org:resource" value="Customer"/>
            </event>
            <event>
                <string key="concept:name" value="Payment Received"/>
                <date key="time:timestamp" value="2023-10-03T16:00:00.000+02:00"/>
                <string key="org:resource" value="Payment Gateway"/>
            </event>
            <event>
                <string key="concept:name" value="Confirm Order"/>
                <date key="time:timestamp" value="2023-10-03T16:30:00.000+02:00"/>
                <string key="org:resource" value="Manager"/>
            </event>
            <event>
                <string key="concept:name" value="Deliver Items"/>
                <date key="time:timestamp" value="2023-10-04T09:45:00.000+02:00"/>
                <string key="org:resource" value="Courier"/>
            </event>
            <event>
                <string key="concept:name" value="Request Return"/>
                <date key="time:timestamp" value="2023-10-05T10:15:00.000+02:00"/>
                <string key="org:resource" value="Customer"/>
            </event>
            <event>
                <string key="concept:name" value="Process Return"/>
                <date key="time:timestamp" value="2023-10-05T14:00:00.000+02:00"/>
                <string key="org:resource" value="Support"/>
            </event>
        </trace>
    </log>
    </example>
    '''
    answer = gpt_request(user_content, system_content)

    def clean_log(text):
        """Очистка сгенерированного XES-лога от лишних символов"""
        text = re.sub(r'^.*?(<\?xml)', r'\1', text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r'(</log>).*?$', r'\1', text, flags=re.DOTALL)
        text = re.sub(r'^\s*', '', text, flags=re.MULTILINE)

        return text

    answer = clean_log(answer)

    # Загрузка файла
    with open("order_process.xes", "w", encoding="utf-8") as f:
        f.write(answer)

    log = read_xes("order_process.xes")  # Используем созданный файл

    # Обнаружение процессного дерева
    process_tree = discover_process_tree_inductive(log)

    # Конвертация в BPMN
    bpmn_model = convert_to_bpmn(process_tree)

    # Сохранение изображения
    parameters = bpmn_visualizer.Variants.CLASSIC.value.Parameters
    gviz = bpmn_visualizer.apply(bpmn_model, parameters={parameters.FORMAT: "png"})
    image_path = "static/bpmn_diagram.png"
    bpmn_visualizer.save(gviz, image_path)

    return image_path