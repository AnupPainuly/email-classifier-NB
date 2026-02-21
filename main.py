from pathlib import Path

def add_file_to_bag_of_words(file_path, bag_of_words):
    with open(file_path, 'r', encoding='latin-1') as file:
        content = file.read()
        tokens = content.split()
        
        for token in tokens:
            bag_of_words[token.upper()] = bag_of_words.get(token.upper(), 0) + 1


def main():

    bag_of_words = {}
    count_file = 0
    for file_path in Path('./data/enron1').rglob('*.txt'):
        count_file += 1
        if file_path.is_file():
            add_file_to_bag_of_words(file_path, bag_of_words)
    print(count_file)


    total_count = 0
    for token, _ in bag_of_words.items():
        total_count += bag_of_words[token]

    print(total_count)



if __name__ == "__main__":
    main()
