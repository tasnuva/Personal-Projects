import requests

"""
This function takes a text prompt as input (question + filtered high-risk reviews selected by the LSTM model + structured prompt of the question), sends an HTTP request to the local host, the llama3 model does the reasoning for the churn risk, and then returns the full response at once. 

"""
def query_llm(prompt, model="llama3"):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "top_p": 0.9
            }
        }
    )

    return response.json()["response"]