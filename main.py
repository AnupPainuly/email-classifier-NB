"""
Naive Bayes Theorem:

P(spam|words) = p(words|spam) * p(spam)
                _______________________
                       p(words)

or

P(C|D) = P(D|C) * P(C) 
        _______________
             P(D)

Intuition:

P(spam|words) =      true positive 
                _______________________
            true positive + false positive

"""
import math
from pathlib import Path

STOP_WORDS_THRESHOLD = 100

def add_file_to_bag_of_words(file_path, bag_of_words):
    with open(file_path, 'r', encoding='latin-1') as file:
        content = file.read()
        tokens = content.split()

        for token in tokens:
            bag_of_words[token.upper()] = bag_of_words.get(token.upper(), 0) + 1

def add_dir_to_bag_of_words(dir_path, bag_of_words):
    for file_path in Path(dir_path).rglob('*.txt'):
        if file_path.is_file():
            add_file_to_bag_of_words(file_path, bag_of_words)

def total_count_bow(bow):
    count = 0
    for word in bow:
        f = bow[word]
        if f < STOP_WORDS_THRESHOLD:
            continue
        count += bow.get(word, 0)
    return count

def tokenizer(message):
    tokens = message.split()
    for i in range(len(tokens)):
        tokens[i] = tokens[i].upper()
    return tokens

def classify_file(bag_of_words_of_spam, spam_total_count,  bag_of_words_of_ham, ham_total_count, file_path):
    total_count = ham_total_count + spam_total_count

    email_bow = {}
    add_file_to_bag_of_words(file_path, email_bow)
    document_prob       =  0
    spam_document_prob  =  0
    ham_document_prob   =  0
    ham_prob            =  ham_total_count/total_count    # P(C)
    spam_prob           =  spam_total_count/total_count   # P(C)
    for token in email_bow:
        freq = bag_of_words_of_spam.get(token, 0) + bag_of_words_of_ham.get(token, 0)

        if freq < STOP_WORDS_THRESHOLD:
            continue

        if bag_of_words_of_spam.get(token, 0) != 0:
            # P(D|C)
            spam_document_prob  +=  math.log(bag_of_words_of_spam.get(token, 0)/spam_total_count)

        if bag_of_words_of_ham.get(token, 0) != 0:
            # P(D|C)
            ham_document_prob   +=  math.log(bag_of_words_of_ham.get(token, 0)/ham_total_count)

        if freq != 0:
            # P(D)
            document_prob       +=  math.log(freq/total_count)

    return spam_document_prob + spam_prob - document_prob, ham_document_prob + ham_prob - document_prob

def classify_dir(bag_of_words_of_spam, spam_total_count,  bag_of_words_of_ham, ham_total_count,file_path):
    ham_email_count = 0
    spam_email_count = 0
    for file_path in Path(file_path).rglob('*.txt'):
        if file_path.is_file():
            spam_p, ham_p = classify_file(bag_of_words_of_spam, spam_total_count, bag_of_words_of_ham, ham_total_count, file_path)
            if spam_p > ham_p:
                spam_email_count += 1
            else:
                ham_email_count += 1
    return spam_email_count, ham_email_count

def main():

    print("Training...")
    bag_of_words_of_spam = {}
    bag_of_words_of_ham = {}
    for i in range(1,6):
        add_dir_to_bag_of_words(f"data/enron{i}/spam", bag_of_words_of_spam)
        add_dir_to_bag_of_words(f"data/enron{i}/ham", bag_of_words_of_ham)

    ham_total_count = total_count_bow(bag_of_words_of_ham)
    spam_total_count = total_count_bow(bag_of_words_of_spam)


    print("classifying spam...")
    spam_email_count, ham_email_count = classify_dir(bag_of_words_of_spam, spam_total_count, bag_of_words_of_ham, ham_total_count, './data/enron6/spam')
    print(f"  spam count: {spam_email_count}")
    print(f"  ham count: {ham_email_count}")

    print("classifying ham...")
    spam_email_count, ham_email_count = classify_dir(bag_of_words_of_spam, spam_total_count, bag_of_words_of_ham, ham_total_count, './data/enron6/ham')
    print(f"  spam count: {spam_email_count}")
    print(f"  ham count: {ham_email_count}")


if __name__ == "__main__":
    main()
