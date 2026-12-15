function [mask_final, masked_img] = define_prism_mask(sessionName, varargin)
%DEFINE_PRISM_MASK Create and manually refine the expression-field mask.
%
% Inputs:
%   sessionName         - SBX filename without extension (e.g. '1401_1112_000')
%
% Optional Name-Value Pairs:
%   'NFrames'           - Number of frames to average (default = 2000)
%   'ClipThreshold'     - Background clip threshold (default = 0.08)
%   'MorphRadius'       - Morphological closing radius (default = 50)
%   'GaussianSigma'     - Sigma for smoothing the mask (default = 5)
%   'AdaptiveSensitivity' - Sensitivity for adaptive thresholding (default = 0.5)
%   'MaskThresholdQuantile' - Quantile threshold for final smooth mask (default = 0.95)
%
% Outputs:
%   mask_final          - Final binary mask
%   masked_img          - Masked grayscale expression image

% Parse input
% --- Input Parser Setup ---
p = inputParser;
p.FunctionName = 'define_prism_mask';

% Required
addRequired(p, 'sessionName', @(x) ischar(x) || isstring(x));

% Optional Name-Value Pairs
defaultNFrames = 2000;
defaultClipThreshold = 0.06; %0.08, change this
defaultMorphRadius = 50;
defaultGaussianSigma = 5;
defaultAdaptiveSensitivity = 0.5;
defaultMaskThresholdQuantile = 0.95;

addParameter(p, 'NFrames', defaultNFrames, @isnumeric);
addParameter(p, 'ClipThreshold', defaultClipThreshold, @isnumeric);
addParameter(p, 'MorphRadius', defaultMorphRadius, @isnumeric);
addParameter(p, 'GaussianSigma', defaultGaussianSigma, @isnumeric);
addParameter(p, 'AdaptiveSensitivity', defaultAdaptiveSensitivity, @isnumeric);
addParameter(p, 'q_thresh', defaultMaskThresholdQuantile, @isnumeric);

% Parse user input
parse(p, sessionName, varargin{:});
opts = p.Results;

%% Load and normalize image
% Robust frame loading for sessions that may have fewer readable frames.
nRead = opts.NFrames;
try
    img = sbxread(sessionName, 0, nRead);
catch ME
    warning('define_prism_mask:sbxreadFallback', ...
        'sbxread failed with NFrames=%d for %s (%s). Trying smaller chunks.', ...
        nRead, char(sessionName), ME.message);
    fallbackReads = unique(max(10, round([nRead/2, nRead/4, 1000, 500, 300, 100, 50])));
    loaded = false;
    for ii = 1:numel(fallbackReads)
        try
            img = sbxread(sessionName, 0, fallbackReads(ii));
            loaded = true;
            break
        catch
        end
    end
    if ~loaded
        rethrow(ME);
    end
end
img = squeeze(img(1,:,:,:));
img_gray = mean(img,3);
img_gray = img_gray(6:end,:);
img_gray = img_gray ./ max(img_gray,[],'all');
img_reserve = img_gray;
img_gray(img_gray < opts.ClipThreshold) = 0;

%% Enhance contrast
img_eq = adapthisteq(img_gray);

% Binarize and clean
bw = imbinarize(img_eq, 'adaptive', 'Sensitivity', opts.AdaptiveSensitivity);
bw_clean = imopen(bw, strel('disk', 1));
bw_clean = imclose(bw_clean, strel('disk', opts.MorphRadius));
bw_clean = imfill(bw_clean, 'holes');

%% Identify the largest roughly square region
stats = regionprops(bw_clean, 'Area', 'BoundingBox', 'Eccentricity', 'Orientation');
areas = [stats.Area];
eccentricities = [stats.Eccentricity];
square_like = eccentricities < 0.8;
[~, idx] = max(areas .* square_like);
mask = ismember(bwlabel(bw_clean), idx);

%% Smooth the mask
cc = bwconncomp(mask);
numPixels = cellfun(@numel, cc.PixelIdxList);
[~, idx] = max(numPixels);
mask_largest = false(size(mask));
mask_largest(cc.PixelIdxList{idx}) = true;

mask_smooth = imgaussfilt(double(mask_largest), opts.GaussianSigma);
mask_final = mask_smooth > opts.q_thresh;

mask_final = imfill(mask_final, 'holes');
mask_final = bwconvhull(mask_final);

% --- NEW: manual editing step -------------------------------------------
disp('Automatic mask ready - launching manual editor (a:add  s:subtract  q:quit)');
% Preserve exact manual edits by default (no convex-hull reshaping).
mask_final = edit_prism_mask(img_reserve, mask_final, 'PostprocessMode', 'none');
% ------------------------------------------------------------------------

% Apply mask after manual curation so returned masked_img matches mask_final.
masked_img = img_gray .* mask_final;

end
