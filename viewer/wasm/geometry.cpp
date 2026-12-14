// Freestanding index over little-endian v1 records. No imported memory or functions.
#include "sampling_maps/coordinates.hpp"
using U=unsigned;
static_assert(sizeof(U)==4);
struct Record { U axes[6]; U label; };
struct Node { U axes[6]; U begin,end,left,right; };
static Record* data;
static Node* tree;
static U* order;
static U used;
static U center(U i,U d){return data[i].axes[d]+data[i].axes[d+1];}
static void swap(U& a,U& b){U t=a;a=b;b=t;}
static U build(U begin,U end){
    U n=used++;
    Node& node=tree[n];
    node.begin=begin;node.end=end;node.left=0;node.right=0;
    U low[3]={~0u,~0u,~0u},high[3]={0,0,0};
    for(U d=0;d<6;d+=2){
        node.axes[d]=~0u;node.axes[d+1]=0;
        for(U j=begin;j<end;j++){
            U i=order[j];
            U l=data[i].axes[d],h=data[i].axes[d+1];
            if(l<node.axes[d])node.axes[d]=l;
            if(h>node.axes[d+1])node.axes[d+1]=h;
            if(l+h>high[d/2])high[d/2]=l+h;
            if(l+h<low[d/2])low[d/2]=l+h;
        }
    }
    if(end-begin<=8)return n;
    U d=0;
    double best=-1;
    for(U j=0;j<3;j++){
        double r=double(high[j]-low[j])/(node.axes[2*j+1]-node.axes[2*j]);
        if(r>best){best=r;d=j*2;}
    }
    U mid=begin+(end-begin)/2;
    U left=begin,right=end;
    // Three-way selection. A bounded fallback can only degrade query speed.
    for(int pass=0;pass<48&&right>left+1;pass++){
        U pivot=center(order[left+(right-left)/2],d);
        U a=left,b=left,c=right;
        while(b<c){
            U v=center(order[b],d);
            if(v<pivot)swap(order[a++],order[b++]);
            else if(v>pivot)swap(order[--c],order[b]);
            else b++;
        }
        if(mid<a)right=a;else if(mid>=c)left=c;else break;
    }
    node.left=build(begin,mid);node.right=build(mid,end);
    return n;
}
static bool intersects(const U* a,const U* b){
    for(U i=0;i<6;i+=2)if(!lsm::intersects_axis(a[i],a[i+1],b[i],b[i+1]))return false;
    return true;
}
static bool overlap(U n,U i){
    const Node& node=tree[n];
    if(!intersects(node.axes,data[i].axes))return false;
    if(node.left)return overlap(node.left,i)||overlap(node.right,i);
    for(U j=node.begin;j<node.end;j++)if(order[j]<i&&intersects(data[order[j]].axes,data[i].axes))return true;
    return false;
}
static bool inside(const U* a,U t,U p,U m){
    return lsm::contains_axis(a[0],a[1],t)&&lsm::contains_axis(a[2],a[3],p)&&lsm::contains_axis(a[4],a[5],m);
}
static U find(U n,U t,U p,U m){
    auto& node=tree[n];
    if(!inside(node.axes,t,p,m))return ~0u;
    if(node.left){
        U i=find(node.left,t,p,m);
        return i==~0u?find(node.right,t,p,m):i;
    }
    for(U i=node.begin;i<node.end;i++)if(inside(data[order[i]].axes,t,p,m))return order[i];
    return ~0u;
}
extern "C" {
extern unsigned char __heap_base;
__attribute__((export_name("base"))) U base(){return reinterpret_cast<U>(&__heap_base);}
__attribute__((export_name("restore"))) void restore(U count){
    data=reinterpret_cast<Record*>(base());order=reinterpret_cast<U*>(data+count);
    tree=reinterpret_cast<Node*>(order+count);
}
__attribute__((export_name("index"))) U index_records(U count){
    if(!count||count>8000000)return 0;
    restore(count);
    used=0;for(U i=0;i<count;i++)order[i]=i;
    build(0,count);
    for(U i=1;i<count;i++)if(overlap(0,i))return 0;
    return used;
}
__attribute__((export_name("lookup"))) int lookup(U t,U p,U m){
    return static_cast<int>(find(0,t,p,m));
}
}
