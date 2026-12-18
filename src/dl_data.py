from datasets import load_dataset

dataset_ag = load_dataset("fancyzhx/ag_news", revision="eb185aade064a813bc0b7f42de02595523103ca4")
dataset_ag.save_to_disk("./data/ag_news")

dataset_db = load_dataset("fancyzhx/dbpedia_14", revision="9abd46cf7fc8b4c64290f26993c540b92aa145ac")
dataset_db.save_to_disk("./data/dbpedia_14")
