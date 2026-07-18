========================================================================
SIMULATION CODE FOR PEER REVIEW (JASSS)
Project Title: Public Opinion Evolution Model Considering Media 
               Perspectives and Comment Section Attention
========================================================================

1. OVERVIEW
-----------
This package contains the complete MATLAB implementation and datasets for the 
model described in the submitted manuscript. The simulation explores how 
comment section attention and media opinions interact to shape group 
polarization, incorporating the Backfire Effect and Bounded Confidence mechanisms.

2. FILE LIST
------------
- unified_simulation.m : [MAIN ENTRY] The primary script to run all simulations.
- update_single.m      : Implementation of the opinion update rules (Eq. 5-11).
- Init_Opinion.m       : Script for initializing agent opinion distributions.
- truefacebooknet.mat  : Adjacency matrix for the Facebook empirical network 
                         (1,446 nodes, sourced from Stanford SNAP).

3. SYSTEM REQUIREMENTS
----------------------
- Software: MATLAB R2020b or later.
- Toolboxes: Statistics and Machine Learning Toolbox (optional, for random sampling).
- Hardware: Standard PC with 8GB+ RAM. 
- Estimated Runtime: ~45-60 minutes for a full parameter sweep (M_init and s).

4. HOW TO RUN
-------------
1. Extract all files into a single folder.
2. Set the MATLAB current directory to this folder.
3. In the Command Window, run the main function with one of the following 
   network parameters:

   >> unified_simulation('full');      % For Fully Connected Network
   >> unified_simulation('ba');        % For BA Scale-free Network
   >> unified_simulation('facebook');  % For Empirical Facebook Network

4. After execution, results will be saved as a .mat file (e.g., results_full.mat) 
   and summary figures will be generated automatically.

5. MAPPING: PAPER VS. CODE
--------------------------
To assist in verification, the following table maps paper notations to code variables:

Paper Notation (Eq.) | Code Variable         | Description
---------------------|-----------------------|----------------------------
epsilon (Eq. 5, 9)   | epsilon               | Trust Threshold
tau (Eq. 6, 9)       | tau                   | Rejection Threshold
s (Eq. 3, 4)         | comment_mix_infect    | Comment Section Attention
m_0 (Eq. 3)          | m_init / M_init       | Initial Media Opinion
P(t) (Eq. 12)        | Var                   | Polarization Intensity
E(t) (Eq. 13)        | Menber                | Extreme Intensity

6. ANONYMITY NOTE
-----------------
In compliance with the double-blind review policy, all author names, 
institutional affiliations, and personal identifiers have been removed 
from the source code and documentation.

========================================================================
(End of README)
