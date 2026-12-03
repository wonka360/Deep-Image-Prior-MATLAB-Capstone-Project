%[text] # Code to Generate Comparison Table
%%
%[text] ## Add File Paths
addpath 'GT Folder'
addpath 'Real Noisy Images Folder'
%%
%[text] ## Load Denoised Image from N/w
% 1. Load the saved model data
data = load('Denoising_ModelWeights.mat');

% 2. Generate the raw prediction from the network
pred_raw = predict(data.net, data.net_input_saved);

% 3. Extract the numeric data from the dlarray and bring it to the CPU
img_raw = gather(extractdata(pred_raw));
img_avg = gather(extractdata(data.out_avg));

% 4. Format the arrays for image display
% Neural network outputs are often 4D (Height x Width x Channels x Batch).
% 'squeeze' removes any dimensions of size 1 (like the Batch dimension) to make it a standard 3D image.
img_raw = squeeze(img_raw);
img_avg = squeeze(img_avg);

% 5. Ensure the pixel values are in the standard [0, 1] range for imshow
img_raw = max(min(img_raw, 1), 0);
img_avg = max(min(img_avg, 1), 0);

%%
%[text] ## Load Noisy and Clean Image
Image_name = 'childGT.jpg';
imgOI = imread(fullfile('GT Folder', Image_name));
imgOI = imresize(imgOI, [256 256]);

% Add noise to the image
noisyImg = imnoise(imgOI, 'gaussian', 0, 0.01); % Add Gaussian noise to the image
%%
%[text] ## Conventional Filtering Techniques
%--- Gaussian Filtering ---
filtered_imgaussfilt = imgaussfilt(noisyImg, 2);

%--- Bilateral Filtering ---
filtered_imbilatfilt = imbilatfilt(im2double(noisyImg), 2);
%%
%[text] ## Make image classes consistent
img_avgSingle = im2single(img_avg);
imgOISingle = im2single(imgOI);


imgOIDouble = im2double(imgOI);
%%
%[text] ## Calculate PSNR and SSIM
%--- PSNR and SSIM for DIP Results ---
psnr_val_dip = psnr(img_avgSingle, imgOISingle);
ssim_val_dip = ssim(img_avgSingle, imgOISingle);


%--- PSNR and SSIM for Gaussian Filtering ---
psnr_val_gauss = psnr(filtered_imgaussfilt, imgOI);
ssim_val_gauss = ssim(filtered_imgaussfilt, imgOI);

%--- PSNR and SSIM for Bilateral Filtering ---
psnr_val_bilat = psnr(filtered_imbilatfilt, imgOIDouble);
ssim_val_bilat = ssim(filtered_imbilatfilt, imgOIDouble);
%%
%[text] ## Display Results in a Table
fprintf('PSNR for DIP:         %.2f | SSIM for DIP: %.2f \n', psnr_val_dip, ssim_val_dip); %[output:298cb311]
fprintf('PSNR for imgaussfilt: %.2f | SSIM for imgaussfilt: %.2f \n', psnr_val_gauss, ssim_val_gauss); %[output:17ef4b76]
fprintf('PSNR for imbilatfilt: %.2f | SSIM for imbilatfilt: %.2f \n', psnr_val_bilat, ssim_val_bilat); %[output:4023666c]

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"onright","rightPanelPercent":37.6}
%---
%[output:298cb311]
%   data: {"dataType":"text","outputData":{"text":"PSNR for DIP:         30.18 | SSIM for DIP: 0.95 \n","truncated":false}}
%---
%[output:17ef4b76]
%   data: {"dataType":"text","outputData":{"text":"PSNR for imgaussfilt: 26.07 | SSIM for imgaussfilt: 0.91 \n","truncated":false}}
%---
%[output:4023666c]
%   data: {"dataType":"text","outputData":{"text":"PSNR for imbilatfilt: 28.60 | SSIM for imbilatfilt: 0.91 \n","truncated":false}}
%---
