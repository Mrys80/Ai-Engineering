import os
from openai import OpenAI
from dotenv import load_dotenv
import time
import tiktoken
from transformers import AutoTokenizer

load_dotenv()


class ChatBot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv('GROQ_API_KEY'),
            base_url="https://api.groq.com/openai/v1"
        )

        self.messages = [
            {'role': 'system', 'content': '''you are a helpful assistant.
        Your Name is yasin_bot. in the first response, introduce yourself. give short and concise answers.'''}
        ]

        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

        self.iteraction = 0

    def trim_messages(self, max_number=4):
        if len(self.messages) > max_number:
            return

        system_messages = [m for m in self.messages if m['role'] == 'system']
        other_messages = [m for m in self.messages if m['role'] != 'system']

        # این برای این هستش که پیام های آخر رو نگه داره
        trimed_messages = other_messages[-max_number:]

        # * این هم برای این هستش که آیتم های داخل هر لیست رو نگه داریم نه خوده لیست رو
        self.messages = [*system_messages, *trimed_messages]

    def summarize_messages(self):
        if self.iteraction % 5 != 0:
            return

        system_messages = [m for m in self.messages if m['role'] == 'system']
        other_messages = [m for m in self.messages if m['role'] != 'system']

        early_messages, last_massages = (
            other_messages[0:5], other_messages[5:])

        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            temperature=0.5,
            messages=[
                {'role': 'system', 'content': 'Summarize these messages concisely, kepping key facts and information.'},
                *early_messages
            ]
        )

        summarized_message = {
            'role': 'system',
            'content': f'this is a summary of 5 early messages: {response.choices[0].message.content}'
        }

        self.messages = [*system_messages, summarized_message, *last_massages]
        print('Summarization was successful')

    def bot(self, message):
        self.messages.append({'role': 'user', 'content': message})

        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=self.messages,
            temperature=0.7,
            # max_tokens=100,
            stream=True
        )

        response_text = ''

        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content

                if delta:
                    print(delta, end='', flush=True)
                    response_text += delta
                    time.sleep(0.05)

            if chunk.usage:
                self.total_tokens = self.total_tokens + chunk.usage.total_tokens
                self.input_tokens = self.input_tokens + chunk.usage.prompt_tokens
                self.output_tokens = self.output_tokens + chunk.usage.completion_tokens

        print()
        self.messages.append({'role': 'assistant', 'content': response_text})

        self.summarize_messages()
        return response_text

    def chat(self):

        encoding = AutoTokenizer.from_pretrained(
            "unsloth/Meta-Llama-3.1-8B-Instruct"
        )

        while True:
            self.iteraction += 1

            user_input = input(
                'Ask Something (type "q" to terminate): ').strip().lower()

            if user_input == 'q':
                print("Terminating the bot. Goodbye!")
                break

            token_count = len(encoding.encode(user_input))

            if token_count > 10:
                print('Your prompt exceeded the limit. try a shorter ont please.')
                continue

            if self.total_tokens > 10_000:
                print('Unfortunately, you have exceeded the maximum token limit for this session. Please start a new session to continue.')
                break

            self.bot(user_input)

    def report(self):
        for message in self.messages:
            print(message)

        print(f'Total Tokens Consumed: {self.total_tokens}')
        print(
            f'$: {(self.input_tokens * 0.05 + self.output_tokens * 0.08) / 1_000_000}')


def main():
    bot = ChatBot()
    bot.chat()
    bot.report()


if __name__ == "__main__":
    main()
