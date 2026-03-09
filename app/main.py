from langchain_core.messages import HumanMessage, SystemMessage
import speech_recognition as sr
from dotenv import load_dotenv
from .graph import create_checkpointed_graph
from langgraph.checkpoint.mongodb import MongoDBSaver  
import os 
load_dotenv()
DB_URI = os.getenv("DB_URI")
config = {
        "configurable": {
            "thread_id": "1"
        }
}

def main():
        r = sr.Recognizer()
        with sr.Microphone() as source:
            print("Say something!")
            r.adjust_for_ambient_noise(source, duration=1)
            r.pause_threshold = 4
            audio = r.listen(source)
        try:
            STT = r.recognize_google(audio)
            initial_state = {
                "messages": [
                    SystemMessage(
                        content="You are an advanced AI Voice Coding Assistant that can write code and run OS commands when needed."
                    ),
                    HumanMessage(content=STT)
                ]
            }
            with MongoDBSaver.from_conn_string(DB_URI) as checkpointer:
                compiled_graph = create_checkpointed_graph(checkpointer=checkpointer)
                for event in compiled_graph.stream(initial_state,config,stream_mode="values"):
                    if "messages" in event:
                        event["messages"][-1].pretty_print()
        except sr.UnknownValueError:
            print("Google Speech Recognition could not understand audio")
        except sr.RequestError as e:
            print("Could not request results from Google Speech Recognition service; {0}".format(e))

main() 