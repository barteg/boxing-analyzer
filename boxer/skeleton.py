"""COCO-17 keypoint layout + anthropometric constants."""

(NOSE, LEYE, REYE, LEAR, REAR, LSHO, RSHO, LELB, RELB, LWRI, RWRI,
 LHIP, RHIP, LKNE, RKNE, LANK, RANK) = range(17)

KP_NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
            "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
            "l_knee", "r_knee", "l_ankle", "r_ankle"]

EDGES = [(LSHO, RSHO), (LSHO, LELB), (LELB, LWRI), (RSHO, RELB), (RELB, RWRI),
         (LSHO, LHIP), (RSHO, RHIP), (LHIP, RHIP), (LHIP, LKNE), (LKNE, LANK),
         (RHIP, RKNE), (RKNE, RANK), (NOSE, LEYE), (NOSE, REYE), (LEYE, LEAR), (REYE, REAR)]

SIDE = {
    "L": dict(sho=LSHO, elb=LELB, wri=LWRI, hip=LHIP, kne=LKNE, ank=LANK),
    "R": dict(sho=RSHO, elb=RELB, wri=RWRI, hip=RHIP, kne=RKNE, ank=RANK),
}
OTHER = {"L": "R", "R": "L"}

# Segment length / standing height (Drillis & Contini), used to estimate body scale in pixels.
SEG_RATIOS = [(LSHO, LHIP, .288), (RSHO, RHIP, .288), (LHIP, LKNE, .245), (RHIP, RKNE, .245),
              (LKNE, LANK, .246), (RKNE, RANK, .246), (LSHO, LELB, .186), (RSHO, RELB, .186),
              (LELB, LWRI, .146), (RELB, RWRI, .146)]
ARM_LEN = 0.332  # shoulder->wrist / height

# Segment mass fractions & CoM location along segment (de Leva 1996, male), glove added to hand.
MASS = dict(head=.0694, trunk=.4346, uarm=.0271, farm=.0162, hand=.0108,
            thigh=.1416, shank=.0433, foot=.0137)
COM_POS = dict(trunk=.4486, uarm=.5772, farm=.4574, hand=.25, thigh=.4095, shank=.4459)

# BGR colours per person
PERSON_COLORS = [(40, 200, 255), (255, 140, 40), (120, 230, 90), (230, 90, 220)]
PUNCH_COLORS = {"jab": (80, 220, 255), "cross": (60, 90, 255), "hook": (255, 160, 60),
                "uppercut": (220, 80, 220)}
