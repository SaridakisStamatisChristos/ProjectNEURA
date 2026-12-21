#include <stdint.h>
#include <stddef.h>
// 12x12 inputs. Anchor each visible half separately.
int align(const uint8_t *image, float *result, size_t count) {
    for (size_t i=0;i<count;i++, image+=144,result+=72) {
        int lo=0, hi=143;
        while(lo<144 && !image[lo]) lo++;
        if(lo==144) return 1;
        while(!image[hi]) hi--;
        int top=lo/12, height=hi/12-top+1;
        if(height>8 || height%2) return 2;
        for(int start=0;start<height;start+=height/2){
            int left=12, end=start+height/2;
            for(int y=start;y<end;y++){
                const uint8_t *p=image+12*(top+y);
                for(int x=0;x<left;x++) if(p[x]){left=x; break;}
            }
            if(left==12) return 3;
            for(int y=start;y<end;y++){
                for(int x=left;x<12;x++){
                    int v=image[12*(top+y)+x];
                    if(!v) continue;
                    if(x-left>=8) return 4;
                    result[8*y+x-left]=(v>=175)?1.0f:-1.0f;
                    result[64+y]+=0.125f;
                }
            }
        }
    }
    return 0;
}
