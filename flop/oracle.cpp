// Independent conditional flop simulation; no code, hand evaluator, or samples from the bot.
// Units throughout: original BB. Every seat bought 100 BB and the three entrants paid 5 BB preflop.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>
using namespace std;
using Money = array<double,3>;
using Flags = array<bool,3>;
using Cards = array<int,7>;
static int straight(int mask){
 for(int hi=12;hi>=4;--hi) if((mask&(31<<(hi-4)))==(31<<(hi-4))) return hi;
 return ((mask & 4111)==4111)?3:-1;
}
static uint32_t encode(int cat, const vector<int>& ranks) {
 uint32_t out=cat;for(int i=0;i<5;++i)out=out*16+(i<(int)ranks.size()?ranks[i]+1:0);return out;
}
static uint32_t showdown(const Cards& c){
 int cnt[13]={},suits[4]={},mask=0,sm[4]={};
 for(int x:c){cnt[x/4]++;suits[x%4]++;mask|=1<<(x/4);sm[x%4]|=1<<(x/4);}
 int flush=-1;for(int s=0;s<4;s++)if(suits[s]>=5)flush=s;
 if(flush>=0){int st=straight(sm[flush]);if(st>=0)return encode(8,{st});}
 int quad=-1,trips=-1,pair=-1;vector<int> pairs, high;
 for(int r=12;r>=0;--r){if(cnt[r])high.push_back(r);if(cnt[r]==4)quad=r;if(cnt[r]>=3&&trips<0)trips=r;if(cnt[r]>=2)pairs.push_back(r);}
 if(quad>=0){for(int k:high)if(k!=quad)return encode(7,{quad,k});}
 if(trips>=0){for(int r:pairs)if(r!=trips){pair=r;break;}if(pair>=0)return encode(6,{trips,pair});}
 if(flush>=0){vector<int> ranks;for(int r=12;r>=0;r--)if(sm[flush]&(1<<r))ranks.push_back(r);return encode(5,ranks);}
 int st=straight(mask);if(st>=0)return encode(4,{st});
 if(trips>=0){vector<int> ranks{trips};for(int r:high)if(r!=trips)ranks.push_back(r);ranks.resize(3);return encode(3,ranks);}
 if(pairs.size()>=2){vector<int> ranks{pairs[0],pairs[1]};for(int r:high)if(r!=pairs[0]&&r!=pairs[1]){ranks.push_back(r);break;}return encode(2,ranks);}
 if(!pairs.empty()){vector<int> ranks{pairs[0]};for(int r:high)if(r!=pairs[0])ranks.push_back(r);ranks.resize(4);return encode(1,ranks);}
 return encode(0,high);
}
static double clamp(double x,double lo=0.025,double hi=0.98){return max(lo,min(hi,x));}
// Visible-only propensity features, calculated anew on each street. Draws and middling
// made hands are deliberately qualitative; four branches test assumptions, not optimality.
static double signal(const Cards& c,int n){
 int cnt[13]={}, pub[13]={}, suit[4]={},mask=0;for(int i=0;i<n;i++){int r=c[i]/4;cnt[r]++;suit[c[i]%4]++;mask|=1<<r;if(i>=2)pub[r]++;}
 int high=12;while(!pub[high])--high;
 int a=c[0]/4,b=c[1]/4,paired=max(cnt[a],cnt[b]),pairs=0;
 for(int x:cnt)pairs+=(x>=2);
 double v=0.08+0.008*max(a,b);
 if(paired>=4)v=.995;else if(paired>=3&&pairs>=2)v=.975;
 else if(*max_element(suit,suit+4)>=5)v=.955;else if(straight(mask)>=0)v=.915;
 else if(paired>=3)v=.90;else if(pairs>=2 && cnt[a]>=2 && cnt[b]>=2 && a!=b)v=.82;
 else if(paired>=2){int k=max(cnt[a]>=2?a:-1,cnt[b]>=2?b:-1);v=k>high?.79:k==high?.66+.007*(a==k?b:a):.38+.010*k;}
 if(v<.9 && *max_element(suit,suit+4)==4 && (suit[c[0]%4]==4||suit[c[1]%4]==4))v+=.19;
 bool draw=false;for(int lo=0;lo<=8;++lo)draw|=__builtin_popcount((mask>>lo)&31)==4;
 if(draw && v<.9)v+=.10;
 return clamp(v,0,1);
}
static double prior(const Cards& c,bool raiser,bool tight){
 int a=max(c[0]/4,c[1]/4),b=min(c[0]/4,c[1]/4);
 double q=.028*a+.025*b+.25*(a==b)+.09*(c[0]%4==c[1]%4)+.04*(a-b<=2);
 double mult=tight?3.5:2.8;return clamp(.20+mult*(q-(raiser?(tight?.52:.45):.40)),.04,.98);
}
struct Deal{
 Money f{},t{};array<uint32_t,3> ranks{};
 array<array<double,3>,5> u{}; // common uniforms per role and event across the action alternatives
 int ordering[3]; // SB is 0, Hero is 1, third player is 2
};
static double cont(double s,double odds,bool tight){return clamp(.15+1.60*(s-odds-(tight?.22:.12)));}
static double value(const Deal& d,int status,double bet,double action,bool tight,bool press){
 if(action==0)return 0; // Fold.
 Money paid{bet,action,status==1?bet:0}; Flags live{true,true,status!=2};
 int ord[3]={0,status==0?1:2,status==0?2:1};int start=status==0?2:0;
 double high=max(bet,action);
 // All players already saw a bet. An actor who owes chips responds in proper clockwise order.
 for(int j=0;j<12;++j){
  int p=ord[(start+j)%3];if(!live[p]||paid[p]>=high)continue;
  double due=high-paid[p],pot=18+paid[0]+paid[1]+paid[2];
  double s=d.f[p];double prob=cont(s,due/(pot+due),tight);
  // Hot continuation: a small value/bluff shove tail. Once someone shoves, no further raise is possible.
  bool hot=press && p!=1 && high<95 && ((s>.86&&d.u[0][p]<.40)||(s>.32&&d.u[0][p]<.018));
  if(hot)paid[p]=high=95;
  else if(d.u[high==95?2:1][p]<prob)paid[p]=high;
  else live[p]=false;
 }
 if(!live[1])return -paid[1];
 int active=live[0]+live[1]+live[2];
 if(press && active>=2 && high<95){
  // One turn bet, with optional overcalls. Hero and opponents use the same public policy.
  double pot=18+paid[0]+paid[1]+paid[2];double sz=min(95-high,ceil(.65*pot*2)/2);
  int op=-1;for(int j=0;j<3;++j){int p=ord[j];if(live[p]&&d.u[3][p]<clamp(.04+1.05*(d.t[p]-.48),.04,.72)){op=j;break;}}
  if(op>=0){int p=ord[op];paid[p]+=sz;pot+=sz;
   for(int j=1;j<=2;j++){int q=ord[(op+j)%3];if(!live[q])continue;
    if(d.u[4][q]<cont(d.t[q],sz/(pot+sz),tight)){paid[q]+=sz;pot+=sz;}else live[q]=false;
   }
  }
 }
 if(!live[1])return -paid[1];
 // Initial 18 includes three equal 5 BB contributions and 3 BB dead blinds.
 // All stacks equal, no live short stacks. All matched chips form one eligible pool.
 double mx=*max_element(paid.begin(),paid.end()),second=-1;int top=int(max_element(paid.begin(),paid.end())-paid.begin());
 for(int p=0;p<3;p++)if(p!=top)second=max(second,paid[p]);
 double refund=mx-second;long long chips=llround((18+paid[0]+paid[1]+paid[2]-refund)*200);
 long long net=chips-min(1000LL,chips/20);
 uint32_t best=0;for(int p=0;p<3;p++)if(live[p])best=max(best,d.ranks[p]);
 int won=0,winner_count=0;
 if(live[1]&&d.ranks[1]==best){
  int earlier=0;for(int p:ord){if(live[p]&&d.ranks[p]==best){if(p!=1&&winner_count==earlier)earlier++;winner_count++;}}
  // All these seats are physically left of BTN in the order given by ord.
  won=net/winner_count+(earlier<(net%winner_count));
 }
 return won/200.0+(top==1?refund:0)-paid[1];
}
struct Stats{
 double w=0,w2=0;array<double,5> s{},w2x{};double xx[5][5]{};
 void add(double weight,const vector<double>& x){w+=weight;double ww=weight*weight;w2+=ww;
  for(size_t i=0;i<x.size();i++){s[i]+=weight*x[i];w2x[i]+=ww*x[i];for(size_t j=0;j<=i;j++)xx[i][j]+=ww*x[i]*x[j];}}
};
int main(){
 ios::sync_with_stdio(false);
 // Known ordering/board-only ties plus exact payout including rake and a returned uncalled bet.
 assert(showdown({48,49,50,51,0,4,8})>showdown({4,5,6,8,9,12,16}));
 assert(showdown({2,3,32,36,40,44,48})==showdown({5,7,32,36,40,44,48}));
 Deal test;test.f={0,0,0};test.ranks={3,4,1};for(auto &u:test.u)u={1,1,1};
 assert(fabs(value(test,2,6,6,false,false)-(30-1.5-6))<1e-9);
 assert(fabs(value(test,2,6,36,false,false)-(30-1.5-6))<1e-9);
 assert(fabs(value(test,1,6,6,false,false)-(36-1.8-6))<1e-9);
 string id;int status,b,seed,n;while(cin>>id>>status>>b>>seed>>n){
  Cards h{};for(int i=0;i<5;i++)cin>>h[i];int m;cin>>m;vector<double> actions(m);for(auto &a:actions)cin>>a;
  vector<int> remaining;for(int c=0;c<52;c++)if(find(h.begin(),h.begin()+5,c)==h.begin()+5)remaining.push_back(c);
  mt19937 rng(seed);uniform_real_distribution<double> unit(0,1);
  Stats stats[2][2];double hscore=signal(h,5);
  for(int draw=0;draw<n;draw++){
   for(int i=0;i<6;i++)swap(remaining[i],remaining[uniform_int_distribution<int>(i,46)(rng)]);
   Cards cs[3]={h,h,h};cs[0][0]=remaining[0];cs[0][1]=remaining[1];cs[2][0]=remaining[2];cs[2][1]=remaining[3];
   Deal d;
   for(int p=0;p<3;p++){auto &c=cs[p];c[5]=remaining[4];c[6]=remaining[5];d.f[p]=p==1?hscore:signal(c,5);d.t[p]=signal(c,6);d.ranks[p]=showdown(c);}
   for(auto &row:d.u)for(auto &r:row)r=unit(rng);
   for(int tight=0;tight<2;tight++){
    double a=d.f[0];double betchance=clamp((tight?.12:.29)+(tight?.95:.68)*(a-(b==18?.26:.10)),.03,.96);
    double odds=b/double(18+2*b);double p=cont(d.f[2],odds,tight);
    double w=prior(cs[0],true,tight)*prior(cs[2],false,tight)*betchance*(status==1?p:status==2?(1-p):1);
    for(int press=0;press<2;press++){vector<double> xs;for(double act:actions)xs.push_back(value(d,status,b,act,tight,press));stats[tight][press].add(w,xs);}
   }
  }
  for(int t=0;t<2;t++)for(int p=0;p<2;p++){auto &z=stats[t][p];
   for(int i=1;i<m;i++)for(int j=0;j<i;j++){double v=(z.s[i]-z.s[j])/z.w;
    double v2=(z.xx[i][i]+z.xx[j][j]-2*z.xx[i][j]-2*v*(z.w2x[i]-z.w2x[j])+v*v*z.w2)/(z.w*z.w)*n/(n-1);
    printf("%s,%d,%d,%d,%.3f,%.3f,%.6f,%.6f,%.1f\n",id.c_str(),seed,t,p,actions[i],actions[j],v,sqrt(max(0.0,v2)),z.w*z.w/z.w2);
   }
  }
 }
 return 0;
}
