%__在指定的搜索空间内随机初始化种群（agents）的位置_______________________________________________________________________%

%This function randomly initializes the position of agents in the search space.
function [X]=initialization(N,dim,up,down)

if size(up,1)==1
    X=rand(N,dim).*(up-down)+down;
end
if size(up,1)>1
    for i=1:dim
        high=up(i);low=down(i);
        X(:,i)=rand(1,N).*(high-low)+low;
    end
    X=double(int32(X));
end