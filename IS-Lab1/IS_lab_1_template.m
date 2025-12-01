% Classification using perceptron

% Reading apple images
A1=imread('apple_04.jpg');
A2=imread('apple_05.jpg');
A3=imread('apple_06.jpg');
A4=imread('apple_07.jpg');
A5=imread('apple_11.jpg');
A6=imread('apple_12.jpg');
A7=imread('apple_13.jpg');
A8=imread('apple_17.jpg');
A9=imread('apple_19.jpg');

% Reading pears images
P1=imread('pear_01.jpg');
P2=imread('pear_02.jpg');
P3=imread('pear_03.jpg');
P4=imread('pear_09.jpg');

% Calculate for each image, colour and roundness
% For Apples
% 1st apple image(A1)
hsv_value_A1=spalva_color(A1); %color
metric_A1=apvalumas_roundness(A1); %roundness
% 2nd apple image(A2)
hsv_value_A2=spalva_color(A2); %color
metric_A2=apvalumas_roundness(A2); %roundness
% 3rd apple image(A3)
hsv_value_A3=spalva_color(A3); %color
metric_A3=apvalumas_roundness(A3); %roundness
% 4th apple image(A4)
hsv_value_A4=spalva_color(A4); %color
metric_A4=apvalumas_roundness(A4); %roundness
% 5th apple image(A5)hsv_value_A5=spalva_color(A5); %color
hsv_value_A5=spalva_color(A5)
metric_A5=apvalumas_roundness(A5); %roundness
% 6th apple image(A6)
hsv_value_A6=spalva_color(A6); %color
metric_A6=apvalumas_roundness(A6); %roundness
% 7th apple image(A7)
hsv_value_A7=spalva_color(A7); %color
metric_A7=apvalumas_roundness(A7); %roundness
% 8th apple image(A8)
hsv_value_A8=spalva_color(A8); %color
metric_A8=apvalumas_roundness(A8); %roundness
% 9th apple image(A9)
hsv_value_A9=spalva_color(A9); %color
metric_A9=apvalumas_roundness(A9); %roundness

%For Pears
%1st pear image(P1)
hsv_value_P1=spalva_color(P1); %color
metric_P1=apvalumas_roundness(P1); %roundness
%2nd pear image(P2)
hsv_value_P2=spalva_color(P2); %color
metric_P2=apvalumas_roundness(P2); %roundness
%3rd pear image(P3)
hsv_value_P3=spalva_color(P3); %color
metric_P3=apvalumas_roundness(P3); %roundness
%2nd pear image(P4)
hsv_value_P4=spalva_color(P4); %color
metric_P4=apvalumas_roundness(P4); %roundness

%selecting features(color, roundness, 3 apples and 2 pears)
%A1,A2,A3,P1,P2
%building matrix 2x5
x1=[hsv_value_A1 hsv_value_A2 hsv_value_A3 hsv_value_P1 hsv_value_P2];
x2=[metric_A1 metric_A2 metric_A3 metric_P1 metric_P2];

xtc=[hsv_value_A4,hsv_value_A5,hsv_value_P3,hsv_value_A9];
xts=[metric_A4,metric_A5,metric_P3,metric_A9];
L=[xtc;xts];

% estimated features are stored in matrix P:
P=[x1;x2];

%Desired output vector
T=[1;1;1;-1;-1]; % <- ČIA ANKSČIAU BUVO KLAIDA!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

%% train single perceptron with two inputs and one output

% generate random initial values of w1, w2 and b
w1 = randn(1);
w2 = randn(1);
b  = randn(1);

% learning rate
eta = 0.1;

% calculate weighted sum with randomly generated parameters
%v1 = <...>; % write your code here
v1 = w1*P(1,1) + w2*P(2,1) + b;

% calculate current output of the perceptron 
if v1 > 0
	y = 1;
else
	y = -1;
end
% calculate the error
e1 = T(1) - y;

% repeat the same for the rest 4 inputs x1 and x2
% calculate wieghted sum with randomly generated parameters
% v2 = <...> ; % write your code here
v2 = w1*P(1,2) + w2*P(2,2) + b;
% calculate current output of the perceptron 
if v2 > 0
	y = 1;
else
	y = -1;
end
% calculate the error
e2 = T(2) - y;

% <...> write the code for another 3 inputs

% 3rd input
v3 = w1*P(1,3) + w2*P(2,3) + b;
if v3 > 0
    y = 1;
else
    y = -1;
end
e3 = T(3) - y;

% 4th input
v4 = w1*P(1,4) + w2*P(2,4) + b;
if v4 > 0
    y = 1;
else
    y = -1;
end
e4 = T(4) - y;

% 5th input
v5 = w1*P(1,5) + w2*P(2,5) + b;
if v5 > 0
    y = 1;
else
    y = -1;
end
e5 = T(5) - y;

% calculate the total error for these 5 inputs 
e = abs(e1) + abs(e2) + abs(e3) + abs(e4) + abs(e5);

% write training algorithm
while e ~= 0 % executes while the total error is not 0
	
    % ----- PARAMETER UPDATE USING ALL 5 TRAINING EXAMPLES -----
    for n = 1:5
        %   calculate output for current example
        v = w1*P(1,n) + w2*P(2,n) + b;
        if v > 0
            y = 1;
        else
            y = -1;
        end
        
        %   calculate error for current example
        e_n = T(n) - y;
        
        %   update parameters using current inputs and current error
        w1 = w1 + eta * e_n * P(1,n);
        w2 = w2 + eta * e_n * P(2,n);
        b  = b  + eta * e_n;
    end
    
    %   Test how good are updated parameters (weights) on all examples used for training
    %   calculate outputs and errors for all 5 examples using current values of {w1, w2, b}
    
    %   calculate 'v1', 'v2', 'v3',... 'v5'
    v1 = w1*P(1,1) + w2*P(2,1) + b;
    v2 = w1*P(1,2) + w2*P(2,2) + b;
    v3 = w1*P(1,3) + w2*P(2,3) + b;
    v4 = w1*P(1,4) + w2*P(2,4) + b;
    v5 = w1*P(1,5) + w2*P(2,5) + b;
    
    %   calculate 'y1', ..., 'y5'
    if v1 > 0, y1 = 1; else, y1 = -1; end
    if v2 > 0, y2 = 1; else, y2 = -1; end
    if v3 > 0, y3 = 1; else, y3 = -1; end
    if v4 > 0, y4 = 1; else, y4 = -1; end
    if v5 > 0, y5 = 1; else, y5 = -1; end
    
    %   calculate 'e1', ... 'e5'
    e1 = T(1) - y1;
    e2 = T(2) - y2;
    e3 = T(3) - y3;
    e4 = T(4) - y4;
    e5 = T(5) - y5;
    
	% calculate the total error for these 5 inputs 
	e = abs(e1) + abs(e2) + abs(e3) + abs(e4) + abs(e5);
end

% results:
disp('Final weights and bias:');
w1, w2, b

%============================================
%%Testing

vt1=w1*L(1,1)+w2*L(2,1)+b;
  if vt1 > 0
            disp("apple")
        else
            disp("pear")
  end

  vt2=w1*L(1,2)+w2*L(2,2)+b;
  if vt2 > 0
            disp("apple")
        else
            disp("pear")
  end
  vt3=w1*L(1,3)+w2*L(2,3)+b;
  if vt3 > 0
            disp("apple")
        else
            disp("pear")
  end
  vt4=w1*L(1,4)+w2*L(2,4)+b;
  if vt4 > 0
            disp("apple")
        else
            disp("pear")
        
  end

