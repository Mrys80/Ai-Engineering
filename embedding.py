from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util

load_dotenv()

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def find_closest(query, sentences):
    embeddings = model.encode(sentences)
    query_embeddings = model.encode(query)

    closest_index = 0
    closest_score = -1

    for index, vector in enumerate(embeddings):
        similarity = util.cos_sim(vector, query_embeddings).item()

        if similarity > closest_score:
            closest_score = similarity
            closest_index = index

    return sentences[closest_index]


def main():

    sentences = [
        "That is a haapy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]

    query = 'I Love cats'

    embeddings = model.encode(sentences)
    query_embeddings = model.encode(query)

    result = util.semantic_search(
        query_embeddings, embeddings, top_k=2)

    print(result)


if __name__ == '__main__':
    main()
