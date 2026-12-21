# Embedder comparison (dev split, k=4)

Paired set: 15 dev questions that have a Hindi translation (answer-absent questions excluded). Hindi = condition 1 (Hindi question, English documents).

| Model | MB (fp32) | max tokens | lang | doc hit@1 | doc hit@k | evidence hit@k |
|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | 91 | 256 | en | 10/15 (67%, 95% CI 42%-85%) | 15/15 (100%, 95% CI 80%-100%) | 9/15 (60%, 95% CI 36%-80%) |
| all-MiniLM-L6-v2 | 91 | 256 | hi | 2/15 (13%, 95% CI 4%-38%) | 7/15 (47%, 95% CI 25%-70%) | 0/15 (0%, 95% CI 0%-20%) |
| paraphrase-multilingual-MiniLM-L12-v2 | 471 | 128 | en | 12/15 (80%, 95% CI 55%-93%) | 14/15 (93%, 95% CI 70%-99%) | 8/15 (53%, 95% CI 30%-75%) |
| paraphrase-multilingual-MiniLM-L12-v2 | 471 | 128 | hi | 9/15 (60%, 95% CI 36%-80%) | 14/15 (93%, 95% CI 70%-99%) | 7/15 (47%, 95% CI 25%-70%) |
| intfloat/multilingual-e5-small | 471 | 512 | en | 14/15 (93%, 95% CI 70%-99%) | 15/15 (100%, 95% CI 80%-100%) | 9/15 (60%, 95% CI 36%-80%) |
| intfloat/multilingual-e5-small | 471 | 512 | hi | 13/15 (87%, 95% CI 62%-96%) | 15/15 (100%, 95% CI 80%-100%) | 6/15 (40%, 95% CI 20%-64%) |

## Silent truncation

| Model | max tokens | chunks over limit | evidence quotes in the ignored tail |
|---|---|---|---|
| all-MiniLM-L6-v2 | 256 | 310/746 | 2/21 |
| paraphrase-multilingual-MiniLM-L12-v2 | 128 | 360/746 | 6/21 |
| intfloat/multilingual-e5-small | 512 | 0/746 | 0/21 |
