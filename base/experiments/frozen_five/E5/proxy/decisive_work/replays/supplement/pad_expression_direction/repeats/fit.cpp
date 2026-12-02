// Build with g++ -O3 -std=c++17 fit.cpp -o fit_gfp
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
using Vec = std::array<double,6>;
struct Fit { double on, off, rate, base, loss; };
double kernel(double s) { return s>0 ? s+10.0*std::expm1(-0.1*s) : 0.; }
Vec make_shape(double on, double off) {
    Vec shape;
    for (int i=0; i<6; ++i) shape[i]=std::max(0.,kernel(18.*i-on)-kernel(18.*i-off));
    return shape;
}
// At fixed baseline the absolute-deviation optimal rate is a bounded weighted median.
Fit evaluate_base(const Vec& y,const Vec& shape,double on,double off,double base) {
    std::array<std::pair<double,double>,6> points;
    int count=0; double total=0.;
    for(int i=1;i<6;++i) if(shape[i]>1e-12) {
        double target=(y[i]-base)/shape[i];
        int j=count;
        for(;j>0 && points[j-1].first>target;--j) points[j]=points[j-1];
        points[j]={target,shape[i]}; ++count; total+=shape[i];
    }
    double rate=.01, cum=0.;
    for(int j=0;j<count;++j) {
        cum+=points[j].second;
        if(2*cum>=total) { rate=std::clamp(points[j].first,.01,1000.); break; }
    }
    double loss=(y[0]-base)*(y[0]-base);
    for(int i=0;i<6;++i) loss+=std::abs(y[i]-base-rate*shape[i]);
    return {on,off,rate,base,loss};
}
Fit evaluate(const Vec& y,double on,double off,bool profile) {
    const Vec h=make_shape(on,off);
    Fit best=evaluate_base(y,h,on,off,y[0]);
    if(!profile) return best;
    // The six absolute residuals have total baseline subgradient at most 6.
    // The quadratic basal penalty therefore bounds any solution to y[0] +/-3.
    double lo=std::max(0.,y[0]-3.),hi=std::min(2*(*std::max_element(y.begin(),y.end())),y[0]+3.);
    const double golden=0.6180339887498948482;
    auto at=[&](double a){ auto fit=evaluate_base(y,h,on,off,a); if(fit.loss<best.loss) best=fit; return fit.loss; };
    double x1=hi-golden*(hi-lo),x2=lo+golden*(hi-lo),f1=at(x1),f2=at(x2);
    for(int k=0;k<17;++k){
        if(f1<=f2){hi=x2; x2=x1;f2=f1;x1=hi-golden*(hi-lo);f1=at(x1);}
        else{lo=x1;x1=x2;f1=f2;x2=lo+golden*(hi-lo);f2=at(x2);}
    }
    return best;
}
Fit refine(const Vec& y,Fit current,double step,bool profile) {
    current=evaluate(y,current.on,current.off,profile);
    const std::array<std::pair<int,int>,16> directions={{{-1,0},{1,0},{0,-1},{0,1},{1,1},{-1,-1},{-1,1},{1,-1},
        {-2,-1},{-1,-2},{2,1},{1,2},{2,-1},{1,-2},{-2,1},{-1,2}}};
    for(;step>.002;step*=.5){
        for(int loop=0;loop<65;++loop){
            Fit best=current;
            for(auto [da,db]:directions){
                double a=std::clamp(current.on+da*step,0.,90.),b=std::clamp(current.off+db*step,0.,90.);
                if(a>b || (a==current.on && b==current.off)) continue;
                auto f=evaluate(y,a,b,profile);
                if(f.loss+1e-8<best.loss) best=f;
            }
            if(best.loss+1e-8>=current.loss) break;
            current=best;
        }
    }
    return current;
}
Fit solve(const Vec& y,double grid) {
    std::vector<Fit> starts;
    for(double on=0;on<=90.;on+=grid) for(double off=on;off<=90.;off+=grid)
        starts.push_back(evaluate(y,on,off,false));
    std::stable_sort(starts.begin(),starts.end(),[](Fit a,Fit b){return a.loss<b.loss;});
    std::vector<Fit> selected;
    for(Fit f:starts){
        bool far=true;
        for(auto prior:selected) if(std::hypot(f.on-prior.on,f.off-prior.off)<2.01*grid) far=false;
        if(far) selected.push_back(f);
        if(selected.size()==6) break;
    }
    Fit best=starts[0];
    for(auto f:selected){
        f=refine(y,f,grid*.5,false);
        f=refine(y,f,.25,true);
        if(f.loss<best.loss) best=f;
    }
    return best;
}
int main(int argc,char** argv){
    const double grid=argc>1?std::stod(argv[1]):3.;
    std::cout<<std::setprecision(15);
    int layout,rep; Vec y;
    while(std::cin>>layout>>rep){
        for(double& value:y) if(!(std::cin>>value)) return 1;
        Fit fit=solve(y,grid);
        std::cout<<layout<<" "<<rep<<" "<<fit.on<<" "<<fit.off<<" "<<fit.rate<<" "<<fit.base<<" "<<fit.loss<<"\n";
    }
}
