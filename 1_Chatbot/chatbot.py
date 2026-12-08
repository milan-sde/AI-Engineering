import dotenv
import os
from openai import OpenAI

#loading the env variables
dotenv.load_dotenv()

#Client Object (inference for communicating with LLM)
llm = OpenAI(
  api_key=os.getenv('GROQ_API_KEY'),
  base_url='https://api.groq.com/openai/v1'
)


def bot(message):
  response = llm.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[{
      'role':'user',
      'content':message
    }])

  return response.choices[0].message.content
  

def main():
  while True:
    user_input = input('Ask something (type "q" to terminate) : ').strip().lower()

    if(user_input == "q"):
      print('Good Luck')
      break
    
    bot_answer = bot(user_input)
    print(bot_answer)


if __name__ == '__main__':
  main()