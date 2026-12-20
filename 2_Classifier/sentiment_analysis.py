import dotenv
import os
from openai import OpenAI
from transformers import pipeline


dotenv.load_dotenv()


class Analyzer:
    def __init__(self):
        # self.llm = OpenAI(
        #     api_key=os.getenv('GROQ_API_KEY'),
        #     base_url='https://api.groq.com/openai/v1'
        # )

        # Using Hugging Face Transformers pipeline for sentiment analysis
        self.classifier = pipeline('zero-shot-classification','typeform/distilbert-base-uncased-mnli')
        
        self.messages = [
            {
                'role': 'system',
                'content': 'Classify the sentiment of the text as positive negative or neutral'
            },
            {
                'role':'user',
                'content':'The movie was amazing!',
            },
            {
                'role':'assistant',
                'content':'sentiment : Positive!'
            },
            {
                'role':'user',
                'content':'The movie was quite good but not interesting.',
            },
            {
                'role':'assistant',
                'content':'sentiment : Neutral'
            },
            {
                'role':'user',
                'content':'The movie was just a time waste',
            },
            {
                'role':'assistant',
                'content':'sentiment : Negative :('
            },


        ]

    def sentiment_analysis(self, text):
        # response = self.llm.chat.completions.create(
        #     model='openai/gpt-oss-20b',
        #     temperature=0.1,
        #     messages=[
        #         *self.messages,
        #         {'role': 'user', 'content': text}
        #     ]
        # )
        labels = ['Positive','Negative','Neutral']
        result = self.classifier(text,candidate_labels=labels)


        # return response.choices[0].message.content
        return result


def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis('This movie is so bad')
    print(sentiment)


if __name__ == '__main__':
    main()
