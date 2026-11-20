# Deep_Learning_Project_Student_Guide — extracted from the instructor PDF

**Provenance:** Text extracted from the uploaded original PDF. This is for Codex source reading; it is **not** the editable LaTeX template nor a faithful image/table reproduction. Refer to original PDF when precise page layout matters.

---

<PARSED TEXT FOR PAGE: 1 / 10>

Deep Learning – Course Project                                                           Student Guide




                       Deep Learning Course Project
                                            Student Guide
                     Write a research paper good enough for a top-tier venue



In short
   • In a team of 3–4, you write a research paper on any deep learning topic.
   • Your paper is judged the way reviewers at NeurIPS, ICML, ICLR or ACL judge papers.
   • The project is worth 12 marks: the paper, the research behind it, and your presentation.
   • If your paper is good enough, you can submit it to a top venue or one of its workshops and
     earn up to 10 bonus marks on top of the 12.
   • The project runs for 4 weeks. Dates are given as Day 1 to Day 30, where Day 1 is the day
     this guide is released; the course page lists the calendar dates.



1 Your project at a glance

 Step   When            What you do             What you hand in                    Graded?

   1    Day 3            Form a team            Team list (3–4 members)             No
   2    Days 1–5        Choose a topic and a    Nothing yet – this goes into your   No
                        venue                   proposal
   3    Day 7            Write a proposal       1-page proposal (PDF, course        Feedback only
                                                template)
   4    Days 8–25       Do the research         Keep everything in your Git         –
                                                repository
   5    Day 19           Mock review            Full draft with your main results   Feedback only
   6    Day 26           Final submission       Paper (PDF + LaTeX source), code,   Yes, 10 marks
                                                peer evaluation
   7    Days 28–30      Presentation            Talk + Q&A                          Yes, 2 marks
   8    Before the      Optional: submit to a   Proof of submission                 Bonus, up to 10
        grade           venue
        deadline




                                                   1

<PARSED TEXT FOR PAGE: 2 / 10>

Deep Learning – Course Project                                                               Student Guide


A week-by-week plan
Four weeks is short for a research paper. Teams that keep to this plan finish on time; teams that fall
a week behind rarely catch up. The plan itself is not graded.


 Week                     By the end of the week, your team has . . .

 Week 1 (Days 1–7)        formed the team; read the 3–5 papers closest to your idea; handed in the
                          proposal; set up the Git repository and the Overleaf project; got one baseline
                          running.
 Week 2 (Days 8–14)       reproduced the baselines; implemented your method; first results on one dataset;
                          drafted Related Work and Method.
 Week 3 (Days 15–21)      main experiments with 3 seeds and the ablations; a full draft handed in on Day
                          19; the mock review back by Day 21.
 Week 4 (Days 22–30)      fixed what the review found; finished the analysis and Limitations; handed in on
                          Day 26; rehearsed the talk; presented on Days 28–30.



2 Step by step
Step 1 – Form a team (by Day 3)

Teams have 3 or 4 members. Pick teammates whose skills complement yours: someone strong in
coding, someone comfortable with maths, someone who writes well. With only four weeks, split the
work from the start so members work in parallel.
Hand in: your team list on the course page.


Step 2 – Choose a topic and a target venue (Days 1–5)

Any deep learning topic is allowed: architectures, optimization, generalization, self-supervised
learning, generative models, reinforcement learning, NLP, computer vision, speech, graphs, efficiency
and compression, robustness, interpretability, fairness, deep learning for science, and more.
Your project can be any of these:

 (a) a new method, or a principled change to an existing one;
 (b) an empirical study that answers a clearly stated question;
 (c) a reproducibility study that tests a published claim and then extends it;
 (d) an analysis that explains why a model behaves the way it does;
 (e) a theoretical result, checked with experiments;
  (f) a non-trivial adaptation of deep learning to a new domain or dataset.

How novel does it need to be? Your novelty score depends on which level your idea reaches:


 Level               What counts

 Main track          A new method or insight that other researchers would act on, with convincing evidence.
 Workshop            A meaningful extension; a non-trivial adaptation to a new domain; a careful test of a
                     published claim under new conditions; a well-analysed negative result.
 Course level        Reproducing a paper with a small change. You will pass, but it is not publishable.
 Not accepted        Re-running a tutorial, a public notebook or existing code; work already published by a
                     team member; work submitted for credit in another course.


                                                     2

<PARSED TEXT FOR PAGE: 3 / 10>

Deep Learning – Course Project                                                           Student Guide


In four weeks, the workshop level is a realistic target for most teams. The main-track level is possible
for a sharply focused project.
Pick a target venue and a fallback workshop. Choose a main-track venue whose deadline falls
soon after the project ends, plus a workshop at a top venue as the fallback. Check the venue’s call
for papers for its deadline, page limit and rules. NLP teams can use ACL Rolling Review, which has
several deadlines a year. Workshop deadlines usually come one to two months before the conference.
Keep it doable in four weeks. You have about two and a half weeks for experiments.

  • Choose models and datasets where one full training run takes hours, not days, on the compute
    you actually have (for example Google Colab, Kaggle notebooks or university GPUs).
  • Ask one sharp question rather than several broad ones.
  • You may build on existing code for baselines and infrastructure, with credit in the paper; the
    contribution itself must be your own.
  • A small, careful experiment scores higher than a large, sloppy one.


Step 3 – Write a one-page proposal (due Day 7)

Download the paper template (report_template.zip) from the course page. In Overleaf, choose
New Project → Upload Project and upload the zip. Your proposal answers, in one page:

  • What problem are you working on, and why does it matter?
  • What is your hypothesis or idea?
  • Which papers are closest to yours, and how will your work differ?
  • Which datasets, baselines and metrics will you use?
  • How much compute do you need, and where will it come from?
  • Which venue are you targeting, and which workshop is your fallback?

Hand in: the proposal as a PDF. You get written feedback by Day 9; it is not graded. Do not wait
for the feedback to start: begin the experiments right away.


Step 4 – Do the research (Days 8–25)

  • Plan before you run. Write your research questions first, then design one experiment for
    each. Fix your data splits, metrics and tuning budget before you look at test results.
  • Compare fairly. Use the strongest relevant baselines, and tune them with the same effort as
    your own method.
  • Run every result at least 3 times with different random seeds, and report the mean ±
    standard deviation.
  • Never tune on the test set. Choose hyperparameters on the validation set only.
  • Run ablations: remove one part of your method at a time to show what each part contributes.
  • Use Git from day one. Every member commits their own work. The repository history is
    part of the evidence for your individual mark.




                                                   3

<PARSED TEXT FOR PAGE: 4 / 10>

Deep Learning – Course Project                                                         Student Guide


Step 5 – Mock review (draft due Day 19)

Submit a full draft with your main results. By Day 21 you receive a review in the same format
conference reviewers use: summary, strengths, weaknesses, questions and scores. You then have five
days to fix what it finds before the final submission.
Hand in: draft paper (PDF). Feedback only, not graded.


Step 6 – Final submission (due Day 26)

Hand in:
  • the paper as a PDF, plus its LaTeX source (the named version – see Section 3);
  • a link to your code repository, with the commit you submit tagged;
  • a confidential peer evaluation of your teammates, from every member.
Graded: R1–R2, T1–T3 and I1–I3 (10 marks), using the rubric in Section 4.


Step 7 – Presentation (Days 28–30)

You give a 12-minute talk, followed by 5 minutes of questions. Every member presents part
of the talk. Use any slide tool; Beamer (LaTeX) is recommended. During Q&A, the graders put
questions to specific members, mostly about the parts each person claimed in the paper’s Author
Contributions section.
Graded: P1 (1 mark, team) and P2 (1 mark, individual).


Step 8 – Submit to a top venue (optional, bonus; before the grade deadline)

If your paper is ready, you can submit it to a top venue or one of its workshops, with the course
instructor’s approval. This earns up to 10 bonus marks. Venue deadlines rarely line up with a
one-month project, so in week 1 check which deadlines fall before the course grade deadline; workshop
deadlines are the most likely fit. See Section 5.


3 Writing the paper
  • LaTeX only, using the course template. Overleaf is fine. Papers written in Word or Google
    Docs are not graded.
  • Length: at most 8 pages of main text, from the Introduction to the Conclusion. Many
    workshops take 4-page papers, so 4–6 strong pages are fine. Limitations, Author Contributions,
    the LLM-Use Statement, references and appendices do not count. Pages beyond the limit are
    not read, as at a real conference.
  • Sections, in this order: Abstract; Introduction, ending with a list of your contributions;
    Related Work; Method; Experimental Setup; Results and Analysis; Conclusion; Limitations;
    Author Contributions; LLM-Use Statement; References; Appendix A: Reproducibility Checklist;
    further appendices if needed. The template already has all of them.
  • Two versions from one source. The template has a switch: \anonymousfalse gives the
    named version you hand in for grading; \anonymoustrue gives the anonymous version for a
    venue submission, removing names, Author Contributions and Acknowledgements.




                                                 4

<PARSED TEXT FOR PAGE: 5 / 10>

Deep Learning – Course Project                                                           Student Guide


  • References: use BibTeX. Every reference must be a real paper, cited correctly. Check each
    one against the publisher’s page or arXiv. An invented reference, including one an AI tool
    made up, is an academic-integrity violation.
  • AI tools (LLMs): you may use them, for example to edit your writing or help with code,
    but you must say how in the LLM-Use Statement. You are responsible for every word, number
    and citation. An AI tool can never be an author.
  • Remove every red [TODO] from the template before you submit.

Your code repository must have: a README that explains setup and gives one command for
each table and figure; an environment file (for example requirements.txt); fixed random seeds;
and configuration files for your experiments.


4 How you are graded

 Part                        Code       Criterion                                             Marks
                                 R1     Structure                                                1
 Report (2)
                                 R2     Content and writing                                      1
                                 T1     Novelty and positioning                                  1
 Theory (4)                      T2     Method design and technical soundness                    2
                                 T3     Experimental design                                      1
                                 I1     Implementation and reproducibility                       1
 Implementation & Results
                                 I2     Experimental rigor                                       2
 (4)
                                 I3     Results analysis                                         1

 Presentation & Teamwork         P1     Presentation (team mark)                                 1
 (2)                             P2     Individual contribution (your own mark)                  1
 Total                                                                                          12


The scale. Each criterion gets a level from 0 to 4, matching the scale NeurIPS and ICLR reviewers
use:

                  Level     Name         Meaning
                    4       Excellent    Good enough for the main track of a top venue
                    3       Good         Good enough for a workshop at a top venue
                    2       Fair         A solid course project, not yet publishable
                    1       Poor         Major flaws
                    0       Missing      Not there, or not attempted


                                                                 your level
                        your marks for a criterion = its weight ×
                                                                     4
For example, T2 has weight 2, so level 3 on T2 earns 2 × 3/4 = 1.5 marks.
Two graders score your paper separately, and your level is the average of the two. If they disagree
by more than one level, they discuss it and agree. You get the full written review back.
Your individual mark. P2 is yours alone: it depends on how well you answer questions about
your own part, and whether the Author Contributions section, the Git history and your teammates’
peer evaluations confirm what you did. If the evidence shows that a member contributed much less
than the rest, the instructor may lower that member’s other marks too.

                                                     5

<PARSED TEXT FOR PAGE: 6 / 10>

Deep Learning – Course Project                                                                         Student Guide


What each level looks like

Report (2 marks)
Criterion       4 – Main-track level 3 – Workshop level               2 – Course level          1 – Poor

R1 Structure    Course template,           Template and sections      A required section        Not in LaTeX or not
(1)             unmodified; all            correct; minor issues      missing or out of place   in the template;
                required sections in       (a figure never referred   (e.g. no Limitations),    several sections
                order; within the page     to, inconsistent           page limit exceeded, or   missing; unreadable
                limit; every figure and    citation style, small      several formatting        figures.
                table numbered,            layout problems).          problems.
                captioned and referred
                to in the text;
                consistent citations.

R2 Content      After the abstract and     Clear overall;             The main point can be     Hard to follow; unclear
and writing     introduction, a reader     contributions listed,      found but takes effort;   claims and
(1)             can say what the           but some are vague; a      contributions not         contributions; citation
                problem, contribution      few unclear passages       listed; long-winded or    errors.
                and main result are;       or notation slips.         disorganised sections.
                each listed
                contribution is specific
                and backed by a
                section; precise writing
                and consistent
                notation; every
                reference real and
                correct.




                                                         6

<PARSED TEXT FOR PAGE: 7 / 10>

Deep Learning – Course Project                                                                          Student Guide


Theory: novelty and methodology (4 marks)
Criterion        4 – Main-track level 3 – Workshop level              2 – Course level          1 – Poor

T1 Novelty      A new method or             A meaningful              Reproducing a paper       Nothing new (a
and             insight a main-track        extension, a              with a small change;      tutorial or existing
positioning (1) reviewer would call         non-trivial adaptation,   related work is just a    code re-run); related
                original; related work      or a careful test of a    list, with no clear       work missing or
                covers the closest and      published claim under     difference stated.        misleading.
                most recent papers          new conditions; the
                and says exactly what       difference from prior
                is different.               work is clear.

T2 Method        Described precisely        Sound and well            Understandable but        Vague, or with a
design and       enough that someone        motivated; small gaps     under-specified, or       technical flaw that
technical        could re-implement it      in the description or     some choices              breaks the claims.
soundness (2)    from the paper alone       reasoning that do not     unexplained; a
                 (equations,                affect the claims.        technical error that
                 pseudo-code); every                                  does not break the
                 design choice                                        main claim.
                 explained;
                 assumptions stated;
                 derivations and proofs
                 correct.

T3               Clear research             Questions and             Experiments not tied      No real experimental
Experimental     questions, each            experiments linked;       to any stated question;   plan; comparisons that
design (1)       answered by an             reasonable baselines      weak or few baselines;    cannot support the
                 experiment; the            and at least one          no ablation.              claims.
                 strongest relevant         ablation; small gaps.
                 baselines; ablations for
                 every component;
                 well-chosen metrics
                 and datasets; protocol
                 fixed before looking at
                 test results.




                                                         7

<PARSED TEXT FOR PAGE: 8 / 10>

Deep Learning – Course Project                                                                         Student Guide


Implementation and results (4 marks)
Criterion       4 – Main-track level 3 – Workshop level              2 – Course level           1 – Poor

I1 Implemen-    The repository runs        Runs after small fixes;   Code present but           Code missing, does not
tation and      from its README on         most details reported;    incomplete or              run, or does not match
reproducibil-   a clean machine; one       one or two results        undocumented; key          the paper.
ity (1)         command per table or       hard to reproduce.        details
                figure; seeds, configs                               (hyperparameters,
                and environment file                                 splits) missing.
                included;
                hyperparameters, data
                splits and compute
                reported in the paper;
                readable code.

I2              Baselines tuned as         Fair comparisons and      Single runs, or baseline   Unfair comparisons,
Experimental    carefully as your          several seeds; small      numbers copied from        test-set leakage, or
rigor (2)       method; at least 3         issues (one baseline      papers that used           results that cannot
                seeds with mean ± std      under-tuned, spread       different settings;        support any claim.
                or confidence intervals;   missing in one table).    ablations incomplete.
                significance checked
                when differences are
                small; clean
                train/validation/test
                split with no tuning on
                test; ablations run and
                reported.

I3 Results      Every claim in the         Claims mostly backed      Results listed without     Claims overstated or
analysis (1)    abstract and               by results; some          analysis (“the table       contradicted by your
                introduction is backed     analysis beyond the       shows X is better”);       own results; no
                by a specific result;      tables; limitations       generic limitations.       limitations.
                explains why the           stated.
                method works or fails
                (error analysis,
                examples, failure
                cases); specific, honest
                limitations; negative
                results reported.


Presentation and teamwork (2 marks)
Criterion       4 – Main-track level 3 – Workshop level              2 – Course level           1 – Poor

P1              Conference-talk         Clear and on time;           Understandable but     Hard to follow; major
Presentation    quality: a clear story  small issues with            disorganised, too much parts missing or
(1, team)       from problem to idea    pacing or visuals.           text, or over time.    unprepared.
                to evidence; readable
                figures; on time; every
                member presents;
                slides support the talk
                instead of repeating
                the paper.

P2 Individual   You answer questions       You answer most           You answer only            You cannot explain
contribution    about your own part        questions correctly;      partly; your               the work you claimed;
(1, you)        and about the method       your contribution is      contribution is modest     your contribution is
                as a whole, correctly      confirmed.                or only partly             not confirmed.
                and confidently; your                                confirmed.
                contribution is
                substantial and
                confirmed by the Git
                history and peer
                evaluations.




                                                         8

<PARSED TEXT FOR PAGE: 9 / 10>

Deep Learning – Course Project                                                                 Student Guide



5 Bonus: submitting to a top venue (up to 10 marks)
Submitting your paper to a real venue is optional. The bonus marks are added on top of your 12
project marks.

 Part                  How you earn it                                                             Points

 B1 Where you submit   Main track of an eligible venue = 6; official workshop of an eligible      0/3/6
                       venue = 3. Counted once, at the highest level you submit to.

 B2 Quality of the     Set by the instructor when approving your submission. 3 = follows all         0–3
 submission            the venue’s rules and is competitive for acceptance; 2 = follows the
                       rules, with weaknesses reviewers will likely point out; 1 = follows the
                       rules but is unlikely to be accepted; 0 = rejected without review for
                       breaking format, anonymity or page-limit rules.

 B3 Acceptance         Accepted (main track, ACL Findings, or workshop), with the decision           0–1
                       arriving before the course grade deadline.

 Maximum               Main track: 6 + 3 + 1 = 10. Workshop: 3 + 3 + 1 = 7.                          10

Is your paper ready? Your grades tell you where to aim:

  • Main track: every T and I criterion at level 3 or higher, T + I worth at least 7 of their 8
    marks, and R1 and R2 at level 3 or higher.
  • Workshop: every T and I criterion at level 3 or higher, and R1 and R2 at level 3 or higher.
  • Otherwise, improve the paper and aim for a later deadline.

Eligible venues. Machine learning: NeurIPS, ICML, ICLR. NLP: ACL, EMNLP, NAACL (through
ACL Rolling Review). Computer vision: CVPR, ICCV, ECCV. General AI: AAAI, IJCAI. Official
workshops held with any of these also count. Any other venue needs the instructor’s approval in
advance. Posting your paper on arXiv alone does not count as a submission.
Rules.

  • Get approval first. The course instructor must approve your paper before you submit and is
    listed as a co-author. The TA is also listed if they contributed substantially. If you submit
    without approval, you get no bonus.
  • Author order: students first, in the order your team agrees on, and the instructor last. Most
    venues do not let you add or remove authors after the deadline, so agree on the list before you
    submit.
  • Proof: send the TA your submission ID, the confirmation email and the PDF exactly as
    submitted. It must be substantially the paper that was graded in the course.
  • Deadline for the bonus: you must submit before the course grade deadline. If a main track
    rejects your paper and you then submit it to a workshop, it counts once, at the higher level.
  • Follow the venue’s rules on anonymity, dual submission, AI-tool use and ethics. Some
    venues require at least one author of each paper to review other submissions.
  • If accepted, most venues require at least one author to register, and many require you to
    present in person. Registration and travel cost money, so ask about funding early.


6 Academic integrity
  • Fabricated or manipulated results: 0 on every T and I criterion, no bonus, and a report
    under the university’s academic-integrity policy.

                                                   9

<PARSED TEXT FOR PAGE: 10 / 10>

Deep Learning – Course Project                                                      Student Guide


  • Invented or wrongly attributed references (including ones made up by an AI tool): 0 on
    R2 and T1, and no bonus.
  • Copying text or code without credit is plagiarism and is handled under university policy.
  • Late submissions follow the course’s late policy.


7 Checklists
Before the final submission                      Before a venue submission (bonus)

□ Compiles from the LaTeX source with no □ Instructor’s approval received
[TODO] left
                                         □ Anonymous version built (\anonymoustrue);
□ Main text is 8 pages or fewer          your own papers cited in the third person
□ Introduction ends with your contributions, each □ Code link anonymised           (e.g.   anony-
backed by a result                                mous.4open.science)
□ Limitations section written                    □ Venue’s current template and page limit applied
□ Author Contributions filled in for every member □ Venue’s own checklist completed (e.g. the
                                                  NeurIPS paper checklist or the ACL Responsible
□ LLM-Use Statement written
                                                  NLP checklist)
□ Every reference checked against its source
                                                  □ Dual-submission rules checked
□ At least 3 seeds, mean ± std reported
                                                  □ OpenReview profiles made for every author, if
□ Reproducibility checklist (Appendix A) an- the venue uses OpenReview (make them early:
swered                                            new profiles can take up to about two weeks to
                                                  be approved)
□ Repository link works; README reproduces
every table and figure; commit tagged             □ Proof of submission sent to the TA
□ Every member submitted their peer evaluation


8 Recommended reading
Four short papers about doing and reporting research well. Read them before you start.

  • Z. C. Lipton and J. Steinhardt. Troubling Trends in Machine Learning Scholarship. ACM
    Queue, 17(1), 2019. — How to write claims reviewers trust.
  • P. Henderson et al. Deep Reinforcement Learning That Matters. AAAI, 2018. — Why seeds
    and fair baselines matter.
  • J. Dodge et al. Show Your Work: Improved Reporting of Experimental Results. EMNLP,
    2019. — How to report tuning budgets and results.
  • J. Pineau et al. Improving Reproducibility in Machine Learning Research. JMLR, 22(164),
    2021. — What a reproducible paper contains.

Questions about the project? Ask on the course page or come to office hours.




                                               10