if __name__ == "__main__":
    from rag_chatbot import ask_question

    answer = ask_question("What is the role of mathematics of AI?")
    print(answer)

    print("\n" + "=" * 50 + "\n")

    answer2 = ask_question("What did i just eat?")
    print(answer2)
