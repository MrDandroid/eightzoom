// Additional analytical sensitivity check (outside the frozen gate): fixed
// range of all available pocket sets weighted by combinations; pending player
// always folds, and every surviving player checks all remaining streets.
#define main flop_audit_main
#include "oracle.cpp"
#undef main
int main(){
 std::string label;Cards h{};while(std::cin>>label>>h[0]>>h[1]>>h[2]>>h[3]>>h[4]){
  unsigned long total=0,won=0,tied=0;
  for(int a=0;a<52;a++)for(int b=a+1;b<52;b++){if(a/4!=b/4)continue;
   if(a/4!=h[2]/4&&a/4!=h[3]/4&&a/4!=h[4]/4)continue;
   if(find(h.begin(),h.begin()+5,a)!=h.begin()+5||find(h.begin(),h.begin()+5,b)!=h.begin()+5)continue;
   Cards v=h;v[0]=a;v[1]=b;
   for(int t=0;t<52;t++)for(int r=t+1;r<52;r++){
    if(t==a||t==b||r==a||r==b||find(h.begin(),h.begin()+5,t)!=h.begin()+5||find(h.begin(),h.begin()+5,r)!=h.begin()+5)continue;
    h[5]=v[5]=t;h[6]=v[6]=r;auto x=showdown(h),y=showdown(v);++total;won+=x>y;tied+=x==y;
   }
  }
  if(!total)return 1;
  printf("%s",label.c_str());
  for(int bet:{6,18}){
   int net=llround(200*(18+2*bet)*.95); // 5% always below the 5BB cap here
   // Hero is behind SB in odd-chip order. No other player remains after fold.
   double value=(double(won)*net+double(tied)*(net/2))/(200.0*total)-bet;
   printf(",%.5f",value);
  }
  printf(",%lu,%lu,%lu\n",total,won,tied);
 }
}
