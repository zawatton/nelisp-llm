#include "llama.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
extern llama_sampler * llama_sampler_init_dry_testing(float,float,int32_t,int32_t,const std::vector<std::vector<llama_token>>&);
static uint32_t X; static uint32_t nx(){X^=X<<13;X^=X>>17;X^=X<<5;return X;}
int main(int c,char**a){std::ifstream in(a[1]);std::string l;while(std::getline(in,l)){std::vector<std::string>f;{std::stringstream s(l);std::string t;while(std::getline(s,t,'\t'))f.push_back(t);}
 auto F=[&](int i){return std::stof(f[i]);};auto I=[&](int i){return std::stoi(f[i]);};
 int nv=I(3);float sc=F(4);X=std::stoul(f[5]);uint32_t seed=std::stoul(f[6]);size_t mk=I(18);
 auto*ch=llama_sampler_chain_init(llama_sampler_chain_default_params());auto add=[&](llama_sampler*s){llama_sampler_chain_add(ch,s);};
 if(f[30]!="-"){std::vector<llama_logit_bias>b;std::stringstream s(f[30]);std::string t;while(std::getline(s,t,',')){auto k=t.find(':');b.push_back({std::stoi(t.substr(0,k)),std::stof(t.substr(k+1))});}add(llama_sampler_init_logit_bias(nv,b.size(),b.data()));}
 std::vector<std::string>sm;{std::stringstream s(f[2]);std::string t;while(std::getline(s,t,','))sm.push_back(t);}
 if(f[1]=="miro1"){add(llama_sampler_init_temp(F(11)));add(llama_sampler_init_mirostat(nv,seed,F(26),F(27),100));}
 else if(f[1]=="miro2"){add(llama_sampler_init_temp(F(11)));add(llama_sampler_init_mirostat_v2(seed,F(26),F(27)));}
 else{for(auto&s:sm){if(s=="penalties")add(llama_sampler_init_penalties(nv,I(14),F(15),F(16),F(17)));
  else if(s=="dry"){if(F(22)!=0&&F(23)>=1&&I(25)!=0)add(llama_sampler_init_dry_testing(F(22),F(23),I(24),I(25),{{1},{2,3}}));}
  else if(s=="top_n_sigma")add(llama_sampler_init_top_n_sigma(F(19)));else if(s=="top_k")add(llama_sampler_init_top_k(I(7)));
  else if(s=="typ_p")add(llama_sampler_init_typical(F(10),mk));else if(s=="top_p")add(llama_sampler_init_top_p(F(8),mk));
  else if(s=="min_p")add(llama_sampler_init_min_p(F(9),mk));else if(s=="xtc")add(llama_sampler_init_xtc(F(20),F(21),mk,seed));
  else add(llama_sampler_init_temp_ext(F(11),F(12),F(13)));}
  if(f[1]=="adapt")add(llama_sampler_init_adaptive_p(F(28),F(29),seed));
  else{bool g=(sm.back()=="temperature"&&F(11)==0&&F(12)==0)||(sm.back()=="top_k"&&I(7)==1);add(g?llama_sampler_init_greedy():llama_sampler_init_dist(seed));}}
 std::cout<<f[0];for(int st=0;st<I(31);st++){std::vector<llama_token_data>d(nv);for(int i=0;i<nv;i++)d[i]={i,((int)(nx()%8192)-4096)/sc,0};
  llama_token_data_array A={d.data(),d.size(),-1,false};llama_sampler_apply(ch,&A);int t=A.selected<0?-1:A.data[A.selected].id;std::cout<<" "<<t;if(t<0)break;llama_sampler_accept(ch,t);}
 std::cout<<std::endl;llama_sampler_free(ch);}}
