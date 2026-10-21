# Retrieval Evaluation Report (dev split)

- Retrieval hit@1: 6/8 (75%, 95% CI 41%-93%) — top retrieved chunk was from the correct document
- Retrieval hit@4: 8/8 (100%, 95% CI 68%-100%) — correct document anywhere in top-4
- Corpus-mode (retrieval + generation) correctness: 7/8 (88%, 95% CI 53%-98%) — compare to evaluate.py's oracle mode
- Corpus-mode faithfulness: 8/8 (100%, 95% CI 68%-100%) — grounded in what was actually retrieved

## Retrieval misses (correct document not in top-k at all)
None.

## Corpus-mode answers not judged both correct and faithful
### pmjay-1 (ayushman_bharat_pmjay)
**Q:** When and where was AB-PMJAY launched?
**Retrieved from:** ['ujjwala_yojana', 'jan_dhan_yojana', 'ayushman_bharat_pmjay', 'ayushman_bharat_pmjay']
**Gold:** It was launched on 23rd September 2018, in the state of Goa, with a simultaneous national launch in Ranchi, Jharkhand.
**Model:** That is not covered by what was retrieved.
**Correctness:** incorrect — The model's answer states that the information is not covered, which is false because the reference answer clearly provides the launch date, location, and simultaneous national launch details.
**Faithful:** True — The model correctly states that the launch information for AB-PMJAY is not present in the provided source documents.
