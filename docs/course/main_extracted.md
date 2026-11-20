# main — extracted from the instructor PDF

**Provenance:** Text extracted from the uploaded original PDF. This is for Codex source reading; it is **not** the editable LaTeX template nor a faithful image/table reproduction. Refer to original PDF when precise page layout matters.

---

<PARSED TEXT FOR PAGE: 1 / 5>

[TODO: A specific, informative title that states the finding
                     or the method]
           First Student
                      Second Student Third Student Fourth Student
                               Professor Name
             Department of [TODO: department], [TODO: university]
       {first,second,third,fourth,professor}@[TODO: university.edu]


                                                Abstract
            [TODO: Problem. Gap. What we do. Main result with a number, e.g. “improves accuracy on
        X from 71.2% to 74.5% (mean of 5 seeds)”.]


1      Introduction
[TODO: Paragraph 1 – the problem and why it matters.] Deep networks such as residual networks
[He et al., 2016] and Transformers [Vaswani et al., 2017] . . .
   [TODO: Paragraph 2 – what existing work does and the gap it leaves.]
   [TODO: Paragraph 3 – our idea and the headline result, with a number.]
   Our contributions are:
      • [TODO: Contribution 1 – e.g. a method that . . . ] (Section 3).
      • [TODO: Contribution 2 – e.g. experiments on . . . showing . . . ] (Section 5).
      • [TODO: Contribution 3 – e.g. an analysis explaining why . . . ] (Section 5).


2      Related Work
[TODO: Theme 1]. [TODO: What this line of work does.] Unlike these methods, we [TODO: the
precise difference].

[TODO: Theme 2]. [TODO: What this line of work does.] Our work differs in [TODO: the precise
difference].


3      Method
3.1     Problem formulation
[TODO: Formal setting.] Given a dataset D = {(xi , yi )}N              d
                                                        i=1 with xi ∈ R , we learn fθ by minimising
                                             [             ]
                           L(θ) = E(x,y)∼D ℓ(fθ (x), y) + λ Ω(θ),                                (1)

where [TODO: define every symbol in Eq. (1)].

3.2     [TODO: Name of your method]
[TODO: The method, with the reason behind each design choice.]


                                                    1

<PARSED TEXT FOR PAGE: 2 / 5>

Algorithm 1 [TODO: Method name]
Require: Data D, learning rate η, number of steps T
 1: Initialise θ0
 2: for t = 0, . . . , T − 1 do
 3:     Sample a mini-batch B ⊂ D
 4:     θt+1 ← θt − η∇θ LB (θt )                                             ▷ [TODO: your update]
 5: end for
 6: return θT



3.3     Analysis
Proposition 1. [TODO: Statement, with all assumptions.]
      [TODO: Proof sketch here; full proof in Appendix C.]


4      Experimental Setup
Research questions.      Our experiments answer:
RQ1 [TODO: Does the method beat the strongest baselines on . . . ?]
RQ2 [TODO: Which component is responsible for the gain? (ablations)]

RQ3 [TODO: When and why does the method fail?]

Datasets.     [TODO: Name, size, licence, train/validation/test split and how the split was made.]

Baselines. [TODO: The strongest relevant baselines, and why each was chosen.] All baselines are
tuned with the same budget as our method: [TODO: budget, e.g. 20 trials of random search].

Metrics.     [TODO: Each metric and why it fits the question.]

Implementation details. [TODO: Framework, optimizer [Kingma and Ba, 2015], learning-rate
schedule, batch size, epochs.] Full hyperparameters are in Appendix B. Every result is the mean ±
standard deviation over [TODO: 5] seeds.

Compute.      [TODO: GPU type and count, hours per run, total GPU-hours.]

Code.     Code: https://github.com/TODO.


5      Results and Analysis
5.1     Main results (RQ1)
[TODO: One-sentence answer to RQ1, with the number.] Table 1 compares our method with the
baselines.

5.2     Ablations (RQ2)
[TODO: Remove one component at a time; report the drop for each.]




                                                   2

<PARSED TEXT FOR PAGE: 3 / 5>

Table 1: [TODO: Main results.] Mean ± std over 5 seeds; best in bold. [TODO: Metric and dataset.]

                       Method        Dataset A       Dataset B     Dataset C
                       Baseline 1   71.2 ± 0.4       63.5 ± 0.9    80.1 ± 0.3
                       Baseline 2   72.0 ± 0.6       64.1 ± 0.7    80.4 ± 0.5
                       Ours         74.5 ± 0.5       66.0 ± 0.8    80.6 ± 0.4




                                        Figure placeholder




                Figure 1: [TODO: A caption that states what the reader should see.]


5.3     Analysis and failure cases (RQ3)
[TODO: Error analysis, qualitative examples, where the method fails and why.]


6      Conclusion
[TODO: What we showed, the main number, and the most important open question.]


Limitations
[TODO: Specific limitation 1 and its consequence.] [TODO: Specific limitation 2 and its conse-
quence.]


Author Contributions
      • First Student: Conceptualization, Methodology, Software. [TODO: e.g. implemented the
        training pipeline and ran the ablations in Section 5.]
      • Second Student: [TODO: roles]. [TODO: what they built or wrote.]
      • Third Student: [TODO: roles]. [TODO: what they built or wrote.]

      • Fourth Student: [TODO: roles]. [TODO: what they built or wrote.]
      • Professor Name: Supervision, Writing – review & editing.


Acknowledgements
[TODO: Compute providers, people who helped, funding. Removed automatically in the anonymous
version.]




                                                 3

<PARSED TEXT FOR PAGE: 4 / 5>

LLM-Use Statement
[TODO: e.g. “We used [tool] to edit the wording of Sections 1 and 6 and to debug plotting code. All
text, code and references were checked by the authors.” or “None.”]


References
Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image
  recognition. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition
 (CVPR), pages 770–778, 2016.
Diederik P. Kingma and Jimmy Ba. Adam: A method for stochastic optimization. In International
  Conference on Learning Representations (ICLR), 2015.
Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez,
  Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. In Advances in Neural Information
  Processing Systems (NeurIPS), volume 30, 2017.


A      Reproducibility Checklist
    1. Claims. Do the claims in the abstract and introduction match the results and their scope?
       [TODO]
       Justification: [TODO: point to the sections]
    2. Limitations. Does the paper discuss its limitations? [TODO]
       Justification: [TODO: ]
    3. Theory. For each theoretical result, are all assumptions stated and a complete proof given?
       [TODO]
       Justification: [TODO: ]
    4. Experimental details. Are data splits, hyperparameters, how they were chosen, and the
       optimizer reported? [TODO]
       Justification: [TODO: ]
    5. Statistical reporting. Are error bars or confidence intervals reported, with the number of seeds
       and how they were computed? [TODO]
       Justification: [TODO: ]
    6. Compute. Are the hardware, the time per run and the total compute reported? [TODO]
       Justification: [TODO: ]
    7. Code and data. Are code and data available, with instructions to reproduce every table and
       figure? [TODO]
       Justification: [TODO: ]
    8. Licences. Are existing datasets, models and code credited, with their licences respected?
       [TODO]
       Justification: [TODO: ]
    9. Broader impact. Are possible negative societal impacts discussed, if any apply? [TODO]
       Justification: [TODO: ]
 10. LLM use. Is any use of LLMs declared in the LLM-Use Statement? [TODO]
       Justification: [TODO: ]


                                                   4

<PARSED TEXT FOR PAGE: 5 / 5>

B     Hyperparameters

     Table 2: Hyperparameters for every method. [TODO: Fill in; include the search ranges.]

                            Hyperparameter         Ours      Baseline 1
                            Learning rate       [TODO: ]      [TODO: ]
                            Batch size          [TODO: ]      [TODO: ]
                            Epochs              [TODO: ]      [TODO: ]



C     Proofs
[TODO: Full proof of Proposition 1, or delete this appendix if there is no theory.]


D     Additional results
[TODO: Extra tables, figures and qualitative examples.]




                                                  5