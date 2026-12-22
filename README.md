# bird-image-classifier

An image classifier for identifying bird species.

## Overview

The classifier currently supports 5 common North American species of the Corvidae family:
* Blue Jay (*Cyanocitta cristata*)
* Black-billed Magpie (*Pica hudsonia*)
* Steller's Jay (*Cyanocitta stelleri*)
* California Scrub Jay (*Aphelocoma california*)
* Canada Jay (*Perisoreus canadensis*)


## The Model

The classifier is a convolutional neural network built with PyTorch. 

**TODO**: Add architecture information, Dropout/BatchNorm, Pooling choice, etc.

## Prerequisites & Installation & Usage

**TODO**

## Roadmap for 0.2.0

[ ] The next version (0.2.0) will add support for 3 more Corvids
    * American Crow (*Corvus brachyhynchos*)
    * Common Raven (*Corvus corax*)
    * Fish Crow (*Corvus ossifragus*)
[ ] Embed simple taxonomic information: we revert to a Genus ID if Species-level has low confidence.


