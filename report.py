"""Produce the English technical report with Windows fonts and the supplied results."""
from pathlib import Path
import json
import csv
import arabic_reshaper
from bidi.algorithm import get_display
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit

root=Path(__file__).resolve().parent
def data(name):
    with (root/'results'/name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))
s=json.loads((root/'results/summary.json').read_text())
m=json.loads((root/'results/model.json').read_text())
for key,fn in [('R','calibri'),('B','calibrib'),('T','georgia'),('A','arial')]:
    pdfmetrics.registerFont(TTFont(key,'C:/Windows/Fonts/'+fn+'.ttf'))
c=canvas.Canvas(str(root/'Technical_Report.pdf'),pagesize=(595,842))
c.setTitle('GrainLab | Machine Learning Decision Support System')
c.setAuthor('GrainLab | 12240492 and 12323556')
ink='#143F35'
muted='#46635A'
green='#146A50'
gold='#A46013'
pale='#E9F3ED'
body='#223E37'
white='#FFFFFF'
def txt(x,y,t,size=12,font='R',color=body,right=False):
    c.setFont(font,size)
    c.setFillColor(HexColor(color))
    (c.drawRightString if right else c.drawString)(x,842-y,str(t))
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col))
    c.rect(x,842-y-h,w,h,fill=1,stroke=0)
def start(no,category,title):
    global y
    rect(0,0,595,6,green)
    txt(44,42,'GRAINLAB     /     '+category.upper(),10,'B',green)
    txt(551,42,'TECHNICAL REPORT     /     %02d'%no,10,'B',muted,True)
    rect(44,56,507,.7,'#BCD0C5')
    txt(44,102,title,25,'T',ink)
    y=134
    rect(44,793,507,.7,'#BCD0C5')
    txt(44,813,'Machine Learning Decision Support System',10,'R',muted)
    txt(551,813,'GrainLab     /     %02d'%no,10,'B',muted,True)
def end():
    print('end',c.getPageNumber(),y)
    assert y<800
    c.showPage()
def p(t,size=12,color=body):
    global y
    for line in simpleSplit(t,'R',size,505):
        txt(44,y,line,size,'R',color)
        y+=size*1.32
    y+=8
def h(t):
    global y
    y+=8
    txt(44,y,t,15,'B',green)
    y+=22
def table(headers,rows,widths,highlight=-1,height=24):
    global y
    assert sum(widths)==507
    y-=7
    for i,row in enumerate([headers]+rows):
        rect(44,y,507,height,ink if not i else pale if i==highlight else '#F3F6F3' if i%2 else white)
        x=44
        for j,(v,w) in enumerate(zip(row,widths)):
            font='B' if not i or i==highlight else 'R'
            size=10.8
            assert pdfmetrics.stringWidth(str(v),font,size)<w-8,(v,w)
            txt(x+w-8 if j else x+8,y+height/2+3.6,v,size,font,white if not i else ink,j>0)
            x+=w
        y+=height
    y+=23
def link(label,url):
    global y
    txt(44,y,label,11,'B',green)
    c.linkURL(url,(44,842-y-3,546,842-y+12),relative=0)
    y+=20
def arabic(t):
    return get_display(arabic_reshaper.reshape(t))

start(1,'Project overview','Rice variety decision support')
txt(44,134,'Machine Learning Decision Support System',15,'B',green)
rect(44,157,507,92,ink)
txt(59,184,'STUDENT ID',10,'B','#BCDCCD')
txt(535,184,'PROJECT TEAM',10,'B','#BCDCCD',True)
for i,(name,number) in enumerate([('احمد ناصر محمود موسى','12240492'),('عبدالقادر مؤيد عبدالقادر عوض','12323556')]):
    txt(59,209+i*25,number,14,'B',white)
    txt(535,209+i*25,arabic(name),14,'A',white,True)
y=267
h('Decision and scope')
p('An operator has measurements from a segmented rice grain. Which of two varieties does the grain resemble, and when should the operator check it manually? GrainLab estimates Cammeo and Osmancik scores from the shape of one grain. The operator retains the final decision.')
p('The proposed workflow assumes a comparable imaging scale and a known two-variety population. It begins after segmentation. The dataset contains measurements only, so the study cannot validate camera settings, segmentation or the identity of a whole batch.')
h('Summary of findings')
p('Six classifier families were compared on the same five validation folds. Logistic regression trained from scratch and k-nearest neighbors scored almost identically. The logistic model needs seven coefficients, an intercept and scaling constants, which makes its decisions easy to reproduce in a browser.')
table(['Test evaluation','Cases','Correct','Accuracy'],[
['Forced choice on every grain','762','704','92.39%'],
['Suggested variety after review rules','657','634','96.50%'],
['Sent for manual inspection','105','Unknown','N/A']],[229,74,92,112],2,27)
p('The application deferred 13.78% of the test cases. Its higher accuracy on the remaining cases reflects that choice. The outcomes of human review are unknown, so the overall accuracy of a combined human and machine process cannot be estimated.')
h('Reproducing the result')
p('Open GrainLab.html to make predictions offline. The original data, Python implementations, fold assignments, model parameters and row-level predictions accompany the report. The README lists the commands for rebuilding and testing the system.')
end()

start(2,'Data and design','What each grain tells us')
p('The UCI Rice (Cammeo and Osmancik) dataset [1] contains 3,810 measurements of individual grains. The source study [2] extracted seven numeric descriptors from images. The class label identifies 2,180 Osmancik (57.2%) and 1,630 Cammeo grains (42.8%).')
h('Feature profile on the 3,048 development rows')
names=['Area','Perimeter','Major axis','Minor axis','Eccentricity','Convex area','Extent']
units=['Pixel count','Boundary length','Long axis','Short axis','Elongation','Hull pixels','Box fill ratio']
table(['Feature','Meaning','Osmancik mean','Cammeo mean','ANOVA F'],
 [[n,units[i]]+[f'{a[i]:,.4f}' if i in [4,6] else f'{a[i]:,.2f}' for a in s['class_means']]+[f"{s['anova'][i]:,.1f}"] for i,n in enumerate(names)],
 [102,102,115,110,78],3)
p('Major axis has the strongest individual class separation. Its mean differs by 29.13 pixels between varieties. Area and convex area correlate at 0.9989. These features carry similar information, so interpreting either coefficient alone can be misleading.')
h('Cleaning and splitting')
p('The loader checks a SHA-256 digest, numeric finiteness, valid labels and unique measurement vectors. It found no missing cells and no duplicate vectors. No records were removed. Median imputation is included within each training fold and leaves these complete data unchanged.')
p('A stratified split with seed 42 reserves 762 test rows. Of the remaining 3,048 rows, 1,744 are Osmancik and 1,304 Cammeo. The source file is ordered by variety. Shuffling before splitting avoids a holdout drawn only from the final class.')
h('Selection without leakage')
p('Within each fold, ANOVA ranks columns by between-class variation relative to within-class variation. The model keeps the best 1, 3, 5 or 7 columns. Each selected value is centered and divided by the training standard deviation. Validation rows use those same transformations.')
p('This filter preserves named inputs. PCA would combine them and could discard a small-variance direction that helps distinguish the varieties. The choice to retain original features also lets an operator check the contribution of each measurement.')
end()

start(3,'Controlled comparison','Six models on the same folds')
p('Each setting used the same shuffled, stratified five-fold split of development data. Macro F1 averages the two class F1 scores equally. F1 is the harmonic mean of precision and recall. The majority rule provides a baseline for a classifier that ignores grain measurements.')
h('Validation results by model family')
ref=[next(r for r in data('grid.csv') if r['model']==q['model']) for q in data('comparison.csv')]
settings=['Most frequent','L2 = 0.0001','Smooth = 1e-9','61 neighbors','Depth 1','Depth 3','C = 10']
def f(v):return format(float(v),'.4f')
table(['Family','Setting','Inputs','Initial','Train','Valid.','SD'],
 [[q['model'],settings[i],q['k'],f(ref[i]['validation']),f(q['train']),f(q['validation']),f(q['sd'])] for i,q in enumerate(data('comparison.csv'))],
 [110,100,54,62,60,63,58],2,25)
p('Initial uses seven inputs and the first parameter in each grid. Train and Valid. report mean macro F1 after tuning. SD is the sample standard deviation of the five validation scores. Exact ties favor fewer inputs. The same folds guide selection, so these scores may be optimistic.',11.5,muted)
h('What varied across the 128 candidate settings')
p('Each of four feature counts was crossed with the following settings. The majority baseline was evaluated separately.')
p('Logistic L2 penalty started at 0.001 and also used 100, 1, 0.1, 0.01, 0.0001, 0.00001 and 0.000001. Gaussian naive Bayes varied variance smoothing over 1e-9, 0.01 and 0.1. Uniform Euclidean KNN used 5, 1, 15, 31 and 61 neighbors.')
p('The Gini tree tested unrestricted depth and depths 1, 2, 3, 4, 6, 8 and 12. The 120-tree random forest tested unrestricted depth and depths 3, 6 and 10. The radial basis SVM used scaled gamma and C values 1, 0.1, 10 and 100.')
h('Why deploy logistic regression?')
p('The unrounded gap to KNN was just 0.000019, far smaller than fold variability. There is no persuasive evidence of superiority. Logistic regression provides a compact, additive score offline. A one-input Gaussian model is a credible alternative if measuring the full set is expensive.')
end()

start(4,'Model behavior','When more complexity hurts')
p('The following comparisons change one setting at a time. They hold the development rows, folds and seven input columns fixed unless the number of selected features is the variable being tested.')
h('Decision tree depth and macro F1')
rows=[r for r in data('grid.csv') if r['model']=='Decision tree' and r['k']=='7']
rows=rows[1:]+rows[:1]
top=y+8
for score in [.88,.91,.94,.97,1.0]:
    pos=top+135*(1-score)/.12
    rect(86,pos,446,.6,'#CDDBD2')
    txt(76,pos+3,f'{score:.2f}',10,'R',muted,True)
for key,col in [('train',green),('validation',gold)]:
    pts=[]
    for i,r in enumerate(rows):
        x=92+i*62
        pos=top+135*(1-float(r[key]))/.12
        if pts:
            c.setStrokeColor(HexColor(col))
            c.setLineWidth(2)
            c.line(pts[-1][0],842-pts[-1][1],x,842-pos)
        c.setFillColor(HexColor(col))
        c.circle(x,842-pos,3.3,fill=1,stroke=0)
        pts.append((x,pos))
        if key=='train':txt(x-5 if i<7 else x-19,top+153,r['parameter'] or 'Unlimited',10)
txt(396,top-10,'Training',11,'B',green)
txt(469,top-10,'Validation',11,'B',gold)
y=top+181
p('The unrestricted tree fits every training example but scores 0.8940 on validation. A depth-one tree scores 0.9307 in training and 0.9260 in validation. The widening gap suggests that deeper splits capture sample-specific details.')
h('Underfitting through excessive regularization')
p('At a penalty of 100, logistic regression shrinks its slopes so far that the majority class wins throughout validation. Training and validation macro F1 both fall to 0.3639. At 0.0001 the corresponding scores are 0.9315 and 0.9316. A small gap alone cannot establish a good fit.')
h('What scaling and feature selection change')
table(['Controlled test','Condition A','Condition B','Change in F1'],[
['KNN, 5 neighbors','Raw  0.8803','Scaled  0.9175','+0.0372'],
['Logistic, L2 = 0.0001','1 input  0.9286','7 inputs  0.9316','+0.0030'],
['Gaussian NB, smoothing 1e-9','7 inputs  0.9195','1 input  0.9293','+0.0098']],[166,110,126,105])
p('Without scaling, pixel counts dominate Euclidean distance. Gaussian naive Bayes assumes independent features within each class. Several correlated size measurements may repeat evidence. The improvement from using major axis alone is consistent with that explanation.')
end()

start(5,'Implementation','Two algorithms from scratch')
h('Logistic regression in scratch.py')
p('Encode Cammeo as 1 and Osmancik as 0. For a standardized row x, compute a linear score z and convert it into an estimated Cammeo probability p. The intercept b remains unpenalized.')
rect(44,y-5,507,63,pale)
txt(60,y+17,'z = b + sum(wj xj)                       p = 1 / (1 + exp(-z))',13,'B',ink)
txt(60,y+42,'Loss = mean[log(1 + exp(z)) - y z] + (lambda / 2) sum(wj²)',13,'B',ink)
y+=83
p('With a leading column of ones in X, the gradient is X transpose times (p - y) divided by the sample count, plus the penalty gradient. The Hessian uses observation weights p(1 - p) and adds lambda to every diagonal entry except the intercept.')
p('Each Newton step solves the Hessian system for a direction. Backtracking halves a step until loss decreases sufficiently. The solver stops when every gradient magnitude is below 1e-9 or raises an error after 80 iterations. Stable log-add-exp arithmetic avoids overflow.')
h('Checks on the fitted model')
p('Seven updates reduced the penalized mean loss from 0.693147 to 0.180562. A finite-difference test checks both derivatives. A separate library solver with C = 1 / (n × lambda) gave a maximum absolute development probability difference below 0.000001.')
h('Nearest neighbors in neighbors.py')
p('The second implementation stores the scaled training rows. For each query it sums squared differences by feature, sorts by distance, then counts the Cammeo votes among the nearest k rows. The square root would preserve the ordering. An odd k avoids a binary voting tie.')
p('For example, the three closest labels 0, 1 and 1 give two Cammeo votes. The fitted comparison uses 61 neighbors and five features. On all 3,048 out-of-fold queries, the scratch implementation agreed with the library classifier used during grid search.')
h('Engineering implications')
p('The direct KNN implementation stores the training matrix and sorts distances per query. Logistic regression needs only a dot product after scaling. In the app, each signed bar is a weight times a standardized value. The bars sum with the intercept to give the log-odds. They cannot establish causation.')
end()

start(6,'Test set and deployment','How often should a person check?')
p('The final model fits all 3,048 development rows. On 762 held-out grains, forced classification gives 92.39% accuracy, 0.9224 macro F1, 0.9773 ROC AUC and a 0.0564 Brier score. ROC AUC evaluates ranking. Brier score measures mean squared probability error.')
table(['Actual variety','Pred. Osmancik','Pred. Cammeo','Precision','Recall','F1'],[
['Osmancik','405','31','0.9375','0.9289','0.9332'],
['Cammeo','27','299','0.9061','0.9172','0.9116']],[110,104,103,68,63,59])
p('The 95% percentile interval for macro F1 is 0.9028 to 0.9407 from 2,000 paired row bootstrap resamples with seed 42. This reflects test sampling variation for one fitted model. It excludes variation from retraining and from different growing or imaging conditions.',11.6,muted)
h('Choosing the review rule on development data')
p('The design goal was to suggest a variety for at least 85% of grains, a working assumption about review capacity. Among eight cutoffs, the highest out-of-fold accuracy meeting this target occurred at 0.80. The app checks the larger of the two class scores.')
table(['Minimum leading score','Coverage','Deferred','Accuracy when routed'],
 [[f"{float(r['cutoff']):.2f}",f"{float(r['coverage']):.2%}",r['reviewed'],f"{float(r['routed_accuracy']):.2%}"] for r in data('policy.csv') if float(r['cutoff']) in [.5,.7,.8,.85,.95]],[155,95,91,166],3,22)
h('What the application does on the test set')
p('The score rule alone defers 104 cases. An additional range check flags one more grain outside development bounds. Together they defer 105 and leave 23 errors among 657 suggestions. The rules capture 35 of the 58 forced-choice errors but also defer 70 correct predictions.')
p('Row 519 is a Cammeo grain that scores 77.75% for Osmancik and goes to review. Row 2726 is Osmancik but scores 86.05% for Cammeo. It passes the threshold incorrectly. Its major axis is 198.73 pixels, closer to the Cammeo mean. A plausible score can still lead to a wrong decision.')
h('Limits and next experiment')
p('The data lack batch and camera identifiers. A random split may overstate performance on new farms. A stronger test would hold out complete batches, verify scale and calibration, and measure human review costs before setting a production threshold.')
end()

start(7,'Application and references','Using the offline application')
p('Open GrainLab.html in a modern browser. Sample A demonstrates a Cammeo suggestion, B an Osmancik suggestion and Borderline a manual review. All three examples come from the development split. Choose Clear form to inspect a new grain.')
c.drawImage(str(root/'assets/demo.png'),44,842-y-290,width=507,height=290,preserveAspectRatio=True,mask='auto')
y+=308
p('Enter both pixel counts, the two full axis lengths, perimeter and extent. The form calculates eccentricity from the axes unless you enter it manually. Choose Classify grain. Correct missing values or inconsistent geometry before interpreting the suggestion.')
h('Evidence and sources')
p('The results folder preserves every fold score, the split membership, policy candidates and predictions. Row numbers start at 1 after the ARFF data marker. The model file contains the scaling constants, ranges, coefficients and decision cutoff.',11.7)
p('[1] UCI Machine Learning Repository (2019). Rice (Cammeo and Osmancik). Original ARFF and citation request included unchanged under CC BY 4.0.',11.5)
link('Dataset DOI  10.24432/C5MW4Z','https://doi.org/10.24432/C5MW4Z')
link('Creative Commons Attribution 4.0 International','https://creativecommons.org/licenses/by/4.0/')
p('[2] Cinar, I. and Koklu, M. (2019). Classification of Rice Varieties Using Artificial Intelligence Methods. International Journal of Intelligent Systems and Applications in Engineering, 7(3), 188-194.',11.5)
link('Study DOI  10.18201/ijisae.2019355381','https://doi.org/10.18201/ijisae.2019355381')
end()
c.save()
