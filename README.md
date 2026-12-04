# Deep-Image-Prior-MATLAB-Capstone-Project
This work was submitted under the Math Works Challenge Projects Program. This project implements Deep Image Prior in MATLAB. Image denoising, inpainting and super resolution problems have been solved using DIP in MATLAB.

# Requirements
MATLAB R2025a+, Image Processing Toolbox, Deep learning ToolBox

Full optimization per script could take up to 4 hours on a CPU. A GPU is highly recommended for faster optimization and it is used automatically if available.

# Theoretical Framework
Image denoising, inpainting and super resolution are some of the standard problems in digital image processing. Solutions to these problems have usually been obtained in two ways. One is hand crafting an image prior (e.g Total Variation (TV)) i.e manually defining what an image looks like so as to shrink the subset of possible image solutions from the infinite set of images that can be generated. The other is training a neural network on a large dataset of images so as to learn realistic image priors from data. 

Deep Image Prior is a new approach to solving these problems which combines some components of the two outlined methods for obtaining solutions to these problems. With Deep Image Prior the neural network itself acts as an image prior. That is the information contained in the degraded image and the neural network is sufficient to obtain a solution with zero training data, zero validation and test data. There is no need to train the neural network. 

Suppose we have the image degradation model: $y = A(x) + n$ where $y$ is the degraded image.

Where $x$ is a clean image that was passed through the degradation function $A()$. There are infinitely many clean images that can take on the value of $x$ to produce $y$. The objective is to recover the clean image $x$ given the degraded image $y$

This can be done by formulating an objective optimization function which consists of a data fidelity term and a Regularization term

```math
\hat{x} = \displaystyle\arg\min_x \underbrace{\|A(x) - y\|^2}_{\text{Data Fidelity}} + \lambda \underbrace{R(x)}_{\text{Regularization Term}}
```

The data fidelity term measures how closely the estimated image $x$ is to the degraded image $y$. This term is to be minimized.

The regularization term is usually a mathematical model which rules out uncharacteristic images. 

In Deep Image prior the CNN itself acts as an image prior, this is because CNNs offer a high impedance to noise. Low frequency structural components are fitted first then later high frequency components after many iterations. The CNN can easily be regularized through early stopping that is stopping the optimization process as high frequency components are about to be fitted. 

The optimization problem for DIP is then formulated as such

```math
R(x) = 
\begin{cases} 
0, & \text{if } x = f_\theta(z) \\ 
\infty, & \text{otherwise} 
\end{cases}
```

where $f_\theta(\cdot)$ is the CNN parameterized by $\theta$, and $z$ is a random noise tensor given as input to the network. $x_o$ is the degraded image

```math
\theta^* = \arg\min\limits_\theta \|A(f_\theta(z)) - x_o\|^2
```
We insert the random noise tensor $z$ into the CNN and search for a solution in the space spanned by the neural network architecture by minimizing $\theta$

**Denoising**

For Denoising no spatial degradation occurs so $A$ = $I$ where $I$ is the identity operator. So $x_o$ = $x$ + $n$ where $n$ is any random noise.

The problem is formulated as:

```math
\theta^* = \arg\min\limits_\theta \|f_\theta(z) - x_o\|^2
```

| Noisy Image | Denoised Image through DIP |
| :---: | :---: |
| <img width="256" height="256" alt="childGTnoise" src="https://github.com/user-attachments/assets/9a52d6e0-d12d-4ee2-8826-acaa3896cf7f" /> | <img width="256" height="256" alt="ChildImgDenoised" src="https://github.com/user-attachments/assets/439f37f9-abc9-4225-93d7-d0d8361f71b9" /> |

**Inpainting**

For inpainting $A$ = $M$ (a binary mask operator). $A$ zeros out corrupted pixel locations

Inpainting is a particular difficult and unbounded problem due to spatial degradation. In this solution the minimization problem was formulated in two distinct ways to address each modality of spatial degradation.

In the table below, the image in column 1, row 1 has undergone severe spatial degradation. It is very difficult to guess the image that was supposed to be formed collectively by the degraded pixels just by looking at it. But as seen in the image in column 2, row 1 DIP is able to do a reconstruction of the severely degraded image.

The minimization problem was formulated as such

```math
\theta^* = \arg\min\limits_\theta \|M \odot f_\theta(z) - x_o\|^2 + \lambda \cdot R(x)
```
For the second image under the 1st column the problem looks deceptively simple. Just by looking at the image, we could make a close accurate guess of what the clean image is supposed to look like. Unconsciously we are using a method called interpolation to make this reconstruction. Because texture is almost uniform in huge regions of the image and there are very few color changes within the image, we can easily fill in missing pixels just by looking at the surrounding pixels.

This information isn't incorporated into the network however and so after optimization while the result is very plausible, there are a lot of annoying and stubborn artifacts such as smeared texts and ghost texts in the reconstructed image.

To counter this problem, we introduce interpolation as a prior in the optimization process by defining the minimization problem as such;

```math
\theta^* = \arg\min_\theta \left( \|M \odot f_\theta(z) - x_o\|^2 + \gamma^{i} \cdot \|H \odot (f_\theta(z) - x_{\text{interp}})\|^2 \right) + \lambda \cdot R(x) 
```
```math
\begin{gather}
H = 1 - M \\
x_{\text{interp}} = \text{region\_fill}(x_o, H) \\
0 < \gamma < 1 \\
i = \text{current iteration count.} \text{   Where} \lim_{i \to \infty} \gamma^i = 0
\end{gather}
```

| Inpainted Image | DePainted Image through DIP |
| :---: | :---: |
| <img width="256" height="256" alt="inpainted_image" src="https://github.com/user-attachments/assets/785a9812-e944-477a-b3f1-bdb84425f58b" /> | <img width="256" height="256" alt="LibraryDepainted" src="https://github.com/user-attachments/assets/cdc7000f-11b0-4015-89e9-2f0d3bb6456f" /> |
| <img width="256" height="256" alt="kate_inpainted" src="https://github.com/user-attachments/assets/1d31346a-dc4b-450c-ad90-f59411dd3b5d" /> | <img width="256" height="256" alt="KateDepainted" src="https://github.com/user-attachments/assets/dbf373d0-7421-40c2-9005-b879c388fca8" /> |


**Super Resolution**

For super resolution $A$ = $d$ a down sampling operator where $d: \mathbb{R}^{rH \times rW \times C} \to \mathbb{R}^{H \times W \times C}$

```math
\theta^* = \arg\min\limits_\theta \|d(f_\theta(z)) - x_o\|^2 + \lambda \cdot R(x)
```

| Low Resolution Image | Increased Resolution through DIP |
| :---: | :---: |
| <img width="384" height="256" alt="childLowRes" src="https://github.com/user-attachments/assets/b3a37c7d-4329-4053-8d8b-3bac2e29bbf1" /> | <img width="384" height="256" alt="childSR" src="https://github.com/user-attachments/assets/82f104ec-97e2-4c3e-8c39-c6b5c62e09a2" /> |

# Comparison Tables
**Denoising**
The following results were computed by comparing the ground truth image (childGT.jpeg in this case) with the output of the respective technique.
| Technique | PSNR (dB) | SSIM |
| :---: | :---: | :---: |
| DIP |30.18 | 0.95 |
| imgaussfilt, sigma = 2 | 26.10 | 0.91 |
| imbilatfilt, sigma = 2 | 28.60 | 0.91 |

# How To Use This Program
Download the folder 'Deep Image Prior Project', open the folder either in MATLAB online or MATLAB Desktop

If you are interested just in the results, open LoadPretrainedWeights.m and run the file end to end. In line 22 assign a file number (1-4) to userChoice variable inorder to switch between the results.

To dive into the entire pipeline from start to finish for Denoising, Inpainting and Super Resolution,

- Open DenoisingWorkflow.m for image denoising.
- Open InpaintingWorkflowPt1.m for image inpainting removal (Severe spatial degradation).
- Open InpaintingWorkflowPt2.m for image inpainting removal (Not so severe spatial degradation, unwanted text on an image).
- Open SuperResolutionWorkflow.m for creating a High Resolution image from a low resolution image.
- Open GenerateComparisonTable.m to generate the comparison table for Image Denoising.



                                            


                   



