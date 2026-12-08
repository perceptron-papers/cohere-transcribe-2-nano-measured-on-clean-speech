# Cohere Transcribe 2 Nano: independent WER check

Model: CohereLabs/cohere-transcribe-2.0-nano (450M params, Apache 2.0)

Test set: LibriSpeech test-clean tar from openslr.org/resources/12, 20 clips, 143.2s audio

WER normalization: lowercase, strip punctuation (jiwer)

- Concatenated WER: 2.40%
- Mean per-clip WER: 2.37%
- Concatenated WER with hyphens split before scoring: 0.48% (2 errors / 417 words)
- Cohere's claim (vendor): Nano 5.22% on the 7 public English sets of the Open ASR Leaderboard
- CPU speed: 9.77x real time on 4 vCPU (NOT comparable to Cohere's H100 vLLM figures)

## What the strict 2.40% actually is

Almost all of the strict-normalizer errors are hyphenation artifacts, not
transcription mistakes: "saw-toothed" vs reference "saw toothed" counts as
errors when punctuation is stripped but hyphens are kept. Splitting hyphens
before scoring leaves exactly 2 real errors in 417 words: "pencilled" heard
as "penciled" (clip 1) and "followed" heard as "fouled" (clip 9). 16 of 20
clips are word-perfect under either normalizer.

## Scope limit (read before quoting the number)

All 20 clips come from one speaker reading one audiobook chapter. Clean,
studio-read speech is the easiest condition on the leaderboard. This run
says nothing about far-field, accented, overlapping, or long-form audio,
which is where Cohere's 5.22% average comes from. Do not quote 0.48% as
"Nano beats its claim": different test, different difficulty.

## Word timestamps (probe rerun with torchaudio installed)

Clip 0, 5.7s: 15 of 15 words timed, monotonic, all timestamps inside the
clip, zero unaligned words. Timestamps work as documented, from the same
encoder pass as the transcript.

## Per-clip

### clip 0 (5.7s, WER 0.00%)

REF: ALL ABOUT HIM WAS A TUMULT OF BRIGHT AND BROKEN COLOR SCATTERED IN BROAD SPLASHES

HYP: All about him was a tumult of bright and broken color, scattered in broad splashes.

### clip 1 (16.57s, WER 7.32%)

REF: THE MERGANSER HAD A CRESTED HEAD OF IRIDESCENT GREEN BLACK A BROAD COLLAR OF LUSTROUS WHITE BLACK BACK BLACK AND WHITE WINGS WHITE BELLY SIDES FINELY PENCILLED IN BLACK AND WHITE AND A BREAST OF RICH CHESTNUT RED STREAKED WITH BLACK

HYP: The merganser had a crested head of iridescent green-black, a broad collar of lustrous white, black back, black and white wings, white belly, sides finely penciled in black and white, and a breast of rich chestnut red streaked with black.

### clip 2 (7.51s, WER 20.00%)

REF: HIS FEET WERE RED HIS LONG NARROW BEAK WITH ITS SAW TOOTHED EDGES AND SHARP HOOKED TIP WAS BRIGHT RED

HYP: His feet were red. His long, narrow beak, with its saw-toothed edges and sharp-hooked tip, was bright red.

### clip 3 (7.6s, WER 0.00%)

REF: BUT HERE HE WAS AT A TERRIBLE DISADVANTAGE AS COMPARED WITH THE OWLS HAWKS AND EAGLES HE HAD NO RENDING CLAWS

HYP: But here he was at a terrible disadvantage as compared with the owls, hawks, and eagles. He had no rending claws.

### clip 4 (7.5s, WER 0.00%)

REF: BUT SUDDENLY STRAIGHT AND SWIFT AS A DIVING CORMORANT HE SHOT DOWN INTO THE TORRENT AND DISAPPEARED BENEATH THE SURFACE

HYP: But suddenly, straight and swift as a diving cormorant, he shot down into the torrent and disappeared beneath the surface.

### clip 5 (4.7s, WER 0.00%)

REF: ONCE FAIRLY A WING HOWEVER HE WHEELED AND MADE BACK HURRIEDLY FOR HIS PERCH

HYP: Once fairly a wing, however, he wheeled and made back hurriedly for his perch.

### clip 6 (4.29s, WER 0.00%)

REF: IT MIGHT HAVE SEEMED THAT A TROUT OF THIS SIZE WAS A FAIRLY SUBSTANTIAL MEAL

HYP: It might have seemed that a trout of this size was a fairly substantial meal.

### clip 7 (14.3s, WER 0.00%)

REF: BUT SUCH WAS HIS KEENNESS THAT EVEN WHILE THE WIDE FLUKES OF HIS ENGORGED VICTIM WERE STILL STICKING OUT AT THE CORNERS OF HIS BEAK HIS FIERCE RED EYES WERE ONCE MORE PEERING DOWNWARD INTO THE TORRENT IN SEARCH OF FRESH PREY

HYP: But such was his keenness that even while the wide flukes of his engorged victim were still sticking out at the corners of his beak, his fierce red eyes were once more peering downward into the torrent in search of fresh prey.

### clip 8 (3.28s, WER 0.00%)

REF: IN DESPAIR HE HURLED HIMSELF DOWNWARD TOO SOON

HYP: In despair, he hurled himself downward too soon.

### clip 9 (4.04s, WER 8.33%)

REF: THE GREAT HAWK FOLLOWED HURRIEDLY TO RETRIEVE HIS PREY FROM THE GROUND

HYP: The great hawk fouled hurriedly to retrieve his prey from the ground.

### clip 10 (6.74s, WER 0.00%)

REF: THE CAT GROWLED SOFTLY PICKED UP THE PRIZE IN HER JAWS AND TROTTED INTO THE BUSHES TO DEVOUR IT

HYP: The cat growled softly, picked up the prize in her jaws, and trotted into the bushes to devour it.

### clip 11 (10.06s, WER 0.00%)

REF: IN FACT HE HAD JUST FINISHED IT THE LAST OF THE TROUT'S TAIL HAD JUST VANISHED WITH A SPASM DOWN HIS STRAINED GULLET WHEN THE BAFFLED HAWK CAUGHT SIGHT OF HIM AND SWOOPED

HYP: In fact, he had just finished it. The last of the trout's tail had just vanished with a spasm down his strained gullet when the baffled hawk caught sight of him and swooped.

### clip 12 (5.04s, WER 0.00%)

REF: THE HAWK ALIGHTED ON THE DEAD BRANCH AND SAT UPRIGHT MOTIONLESS AS IF SURPRISED

HYP: The hawk alighted on the dead branch and sat upright, motionless, as if surprised.

### clip 13 (15.0s, WER 0.00%)

REF: LIKE HIS UNFORTUNATE LITTLE COUSIN THE TEAL HE TOO HAD FELT THE FEAR OF DEATH SMITTEN INTO HIS HEART AND WAS HEADING DESPERATELY FOR THE REFUGE OF SOME DARK OVERHANGING BANK DEEP FRINGED WITH WEEDS WHERE THE DREADFUL EYE OF THE HAWK SHOULD NOT DISCERN HIM

HYP: Like his unfortunate little cousin, the teal, he too had felt the fear of death smitten into his heart, and was heading desperately for the refuge of some dark overhanging bank, deep fringed with weeds, where the dreadful eye of the hawk should not discern him.

### clip 14 (4.67s, WER 0.00%)

REF: THE HAWK SAT UPON THE BRANCH AND WATCHED HIS QUARRY SWIMMING BENEATH THE SURFACE

HYP: The hawk sat upon the branch and watched his quarry swimming beneath the surface.

### clip 15 (2.33s, WER 0.00%)

REF: ALMOST INSTANTLY HE WAS FORCED TO THE TOP

HYP: Almost instantly, he was forced to the top.

### clip 16 (3.92s, WER 0.00%)

REF: STRAIGHTWAY THE HAWK GLIDED FROM HIS PERCH AND DARTED AFTER HIM

HYP: Straightway the hawk glided from his perch and darted after him.

### clip 17 (3.66s, WER 0.00%)

REF: BUT AT THIS POINT IN THE RAPIDS IT WAS IMPOSSIBLE FOR HIM TO STAY DOWN

HYP: But at this point in the rapids, it was impossible for him to stay down.

### clip 18 (10.45s, WER 0.00%)

REF: BUT THIS FREQUENTER OF THE HEIGHTS OF AIR FOR ALL HIS SAVAGE VALOR WAS TROUBLED AT THE LEAPING WAVES AND THE TOSSING FOAM OF THESE MAD RAPIDS HE DID NOT UNDERSTAND THEM

HYP: But this frequenter of the heights of air, for all his savage valor, was troubled at the leaping waves and the tossing foam of these mad rapids. He did not understand them.

### clip 19 (5.81s, WER 11.76%)

REF: AS HE FLEW HIS DOWN REACHING CLUTCHING TALONS WERE NOT HALF A YARD ABOVE THE FUGITIVE'S HEAD

HYP: As he flew, his down-reaching, clutching talons were not half a yard above the fugitive's head.

## Probes

Word timestamps (rerun with torchaudio): clip 0, 5.7s, 15 of 15 words timed,
monotonic, all timestamps inside the clip, zero unaligned words.

Clean vs verbatim (model card example audio): verbatim keeps "uh" and the
repeated "go go"; clean drops both, as documented.

Language detection: Spanish clip with language=None transcribed in Spanish:
"Esto parece tener sentido, ya que en la Tierra no se percibe su movimiento,
¿cierto?"
