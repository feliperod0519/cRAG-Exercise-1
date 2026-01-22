from dotenv import load_dotenv
from graph.graph import app

def main():
    print("Hello from advanced cRAG!")
    load_dotenv()
    print("Testing a pertinent query")
    print(app.invoke(input={"question":"what is agent memory?"})) 
    #print("Testing a non-pertinent query")
    #print(app.invoke(input={"question":"how can I make pizza?"})) 

if __name__ == "__main__":
    main()
