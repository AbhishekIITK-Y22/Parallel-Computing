#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <string.h>
#include <float.h>

#define F MPI_FLOAT
// Convenience macros.
#define f(i,a,b) for (int i = (a); i < (b); i++)
#define rep(i,n) for (int i = 0; i < (n); i++)
#define world MPI_COMM_WORLD
#define null MPI_PROC_NULL
#define ignore MPI_STATUSES_IGNORE
#define final MPI_Finalize()
#define rnull MPI_REQUEST_NULL
//here I am checking if the grid point (x,y,z) lies within the process’s subdomain.
int in_subdomain(int x, int y, int z,
                 int startx, int starty, int startz,
                 int blnx, int blny, int blnz) {
    return (x >= startx && x < startx + blnx &&
            y >= starty && y < starty + blny &&
            z >= startz && z < startz + blnz);
}

int main(int argc, char **argv) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(world, &rank);
    MPI_Comm_size(world, &size);

    if (argc != 10) {
        if (rank == 0)
            printf("Usage: %s input_file PX PY PZ NX NY NZ NC output_file\n", argv[0]);
        final;
        return 1;
    }
    double time1, time2, time3;
    time1 = MPI_Wtime();

    // Parse runtime arguments.
    char *inputfile  = argv[1];
    int px           = atoi(argv[2]);
    int py           = atoi(argv[3]);
    int pz           = atoi(argv[4]);
    int nx           = atoi(argv[5]);
    int ny           = atoi(argv[6]);
    int nz           = atoi(argv[7]);
    int nc           = atoi(argv[8]);
    char *outputfile = argv[9];

    if (size != px * py * pz) {
        if (rank == 0)
            printf("Error: PX*PY*PZ != number of processes\n");
        final;
        return 1;
    }

    /********* Domain Decomposition *********/


    // Each process gets a block: blnx = nx/px, blny = ny/py, blnz = nz/pz.
    int blnx = nx / px;
    int blny = ny / py;
    int blnz = nz / pz;

    /*-------coordinates of the process-------*/

    int prx = rank % px;
    int pry = (rank / px) % py;
    int prz = rank / (px * py);
    int startx = prx * blnx;
    int starty = pry * blny;
    int startz = prz * blnz;

    /*------ creating a communicator for processes in the same Z-slab ---------*/
    /*---The decomposition that I have planned is such that the z coordinated process is going to read the data and distribute it*/
    // Processes sharing the same value of prz (z-coordinate) are in one slab.

    int slab_color = prz;
    int slab_key = (pry * px) + prx; //ordering by (pry, prx)

    MPI_Comm slab_comm;
    MPI_Comm_split(world, slab_color, slab_key, &slab_comm);

    int slab_rank, slab_size;
    MPI_Comm_rank(slab_comm, &slab_rank);
    MPI_Comm_size(slab_comm, &slab_size);

    /*----aggregator_flag marks the one that have process rank_x and process rank_y equal to 0--*/
    int aggregator_flag =(prx==0 && pry==0)? 1:0;

    float *local_data = (float *) malloc(blnz * blny * blnx * nc * sizeof(float));

    if (!local_data) {
        if (rank == 0)
            printf("Memory allocation for local_data failed\n");
        final;
        return 1;
    }

    // Determine if the file is binary by the extension.
    int is_binary = 0;
    const char *dot = strrchr(inputfile, '.');
    if (dot && (strcmp(dot, ".bin") == 0))
        is_binary = 1;
    /* ---- I have managed the case where the file whether binary or text both can be read ---- */
    if (is_binary) {
        if (aggregator_flag) {
            //file descriptor
            FILE *fp = fopen(inputfile, "rb");
            if (!fp) {
                if (rank == 0) printf("Error opening file %s\n", inputfile);
                final;
                return 0;
            }
            f(z , startz , startz + blnz)
            {
                long offset = (long)z * ny*nx* nc* sizeof(float);//setting the offset
                fseek(fp, offset, SEEK_SET);//seeking the file to the offset
                float *plane_buffer =(float *) malloc(nx *ny *nc * sizeof(float));
                //defining the plane buffer which is storing the data need to share the data
                if (!plane_buffer) {
                    printf("Aggregator rank = %d: Memory allocation for plane_buffer failed\n", rank);
                    fclose(fp);
                    final;
                    return 0;
                }
                size_t items_read = fread(plane_buffer, sizeof(float), nx * ny * nc, fp);
                if (items_read !=nx*ny*nc) {
                    printf("Aggregator rank %d: Error reading plane %d from file\n", rank, z);
                    free(plane_buffer);
                    fclose(fp);
                    final;
                    return 0;
                }
                // finding the elements for the plane buffer
                rep(dyi , py){
                    rep(dxi , px){
                        //dest_rank tells about which process shall the data be shared
                        int dest_rank = (prz * (px * py))+(dyi * px) + dxi;
                        float *subplane = (float*)malloc(blnx*blny*nc*sizeof(float));
                        if (!subplane) {
                            printf("Aggregator rank %d: Memory allocation for subplane failed\n", rank);
                            free(plane_buffer);
                            fclose(fp);
                            final;
                            return 0;
                        }
                        int x_start = dxi*blnx;
                        int y_start = dyi*blny;
                        int idx = 0;
                        f(y , y_start , y_start + blny){
                            f(x , x_start , x_start + blnx){
                                int src_idx =((y * nx)+x) * nc;
                                // it finds the source index
                                memcpy(&subplane[idx*nc], &plane_buffer[src_idx], nc*sizeof(float));
                                idx++;
                            }
                        }
                        int local_z = z-startz; // local index within the slab.
                        
                        int local_offset = local_z*(blnx * blny * nc);
                        if (dest_rank==rank) {
                            memcpy(&local_data[local_offset], subplane, blnx*blny*nc*sizeof(float));
                        } else {
                            MPI_Send(subplane, blnx * blny * nc, F, dest_rank, local_z, world);
                        }
                        free(subplane);
                    }
                }
                free(plane_buffer);
            }
            fclose(fp);
        } else {
            int aggregator_world_rank=(prz*(px * py)); // (0,0) in the slab
            rep(z_local , blnz){
                MPI_Recv(&local_data[z_local *(blnx*blny*nc)], blnx*blny*nc,
                         F, aggregator_world_rank, z_local, world, ignore);
            }
        }
    } else {
        /*-----for the txt file-------*/
        if (aggregator_flag) {
            FILE *fp = fopen(inputfile, "r");
            if (!fp) {
                if (rank == 0)printf("Error opening text file %s\n", inputfile);
                final;
                return 0;
            }
            int tokens_per_plane = nx*ny*nc;
            /*plane buffer*/
            float *plane_buffer=(float*)malloc(tokens_per_plane*sizeof(float));
            if (!plane_buffer) {
                printf("Aggregator rank %d: Memory allocation for plane_buffer failed\n", rank);
                fclose(fp);
                final;
                return 0;
            }
            rep(z , nz) {
                rep(i , tokens_per_plane){
                    if (fscanf(fp,"%f", &plane_buffer[i])!=1) {
                        printf("Aggregator rank %d: Error reading token for plane %d\n", rank, z);
                        free(plane_buffer);
                        fclose(fp);
                        final;
                        return 0;
                    }
                }
                if (z >= startz && z < startz + blnz) {
                    rep(dyi , py) {
                        rep(dxi , px){
                            int dest_rank = (prz*(px*py))+(dyi*px) + dxi;
                            float *subplane = (float*)malloc(blnx*blny* nc * sizeof(float));
                            if (!subplane) {
                                printf("Aggregator rank %d: Memory allocation for subplane failed\n", rank);
                                free(plane_buffer);
                                fclose(fp);
                                final;
                                return 0;
                            }
                            int x_start = dxi * blnx;
                            int y_start = dyi * blny;
                            int idx = 0;
                            f(y , y_start , y_start + blny) {
                                f(x , x_start , x_start + blnx){
                                    int src_idx = ((y * nx) + x) * nc;
                                    memcpy(&subplane[idx * nc], &plane_buffer[src_idx], nc * sizeof(float));
                                    idx++;
                                }
                            }
                            int local_z = z - startz;
                            int local_offset = local_z *(blnx*blny*nc);
                            if (dest_rank==rank) {
                                memcpy(&local_data[local_offset], subplane, blnx * blny * nc * sizeof(float));
                            } else {
                                MPI_Send(subplane, blnx * blny * nc, F, dest_rank, local_z, world);
                            }
                            free(subplane);
                        }
                    }
                }
            }
            free(plane_buffer);
            fclose(fp);
        } else {
            int aggregator_world_rank = (prz * (px * py));
            for (int z_local = 0; z_local < blnz; z_local++) {
                MPI_Recv(&local_data[z_local * (blnx * blny * nc)], blnx * blny * nc,
                         F, aggregator_world_rank, z_local, world, ignore);
            }
        }
    }

    MPI_Barrier(world);
    time2 = MPI_Wtime();

    /*---- at this Point, local_data contains the correct subdomain data ------*/
    int paddnx = blnx + 2;
    int paddny = blny + 2;
    int paddnz = blnz + 2;
    float padded[paddnx*paddny*paddnz];  
    //For ghost layers.
    
    // Initialize per-time step counters and extreme values.
    int mincount[nc], maxcount[nc];
    float globalmins[nc], globalmaxs[nc];
    rep(t, nc) {
        mincount[t] = 0;
        maxcount[t] = 0;
        globalmins[t] = FLT_MAX;
        globalmaxs[t] = -FLT_MAX;
    }

    // ---loop over each time step(Compute Local Extrema)---
    /*------ the case below is of building of the padded array where the ghost cells are filled with float value = 0.0 and the other ones are filled with values corresponding to their values in grid---*/

    rep(t, nc) {
        //build the padded array from local_data for the current time step.
        f(z, 0, paddnz) {
            f(y, 0, paddny) {
                f(x, 0, paddnx) {
                    int p_idx = z * (paddny * paddnx) + y * paddnx + x;
                    if (x >= 1 && x <= blnx && y >= 1 && y <= blny && z >= 1 && z <= blnz) {
                        int local_idx = ((z - 1) * (blny * blnx) + (y - 1) * blnx + (x - 1));
                        padded[p_idx]=local_data[local_idx * nc + t];
                    } else {
                        //the values in ghost cells are filled with 0.0
                        padded[p_idx]=0.0;
    }}}}
        /* --- Halo Exchange in X Direction --- */
        int fsize=blny*blnz;
        float send_left[fsize],recv_left[fsize];
        float send_right[fsize],recv_right[fsize];
        f(z,1,blnz + 1) {
            f(y,1,blny + 1) {
                int index = (z-1) * blny+(y - 1);
                send_left[index] = padded[z *(paddny*paddnx) + y*paddnx +1];
                send_right[index] = padded[z * (paddny*paddnx) + y*paddnx + blnx];
            }
        }
        MPI_Request req[4];
        // checking existence of left and right
        int left = (prx > 0)?(prz * (px * py) + pry * px + (prx - 1)) :null;
        int right = (prx < px - 1)?(prz *(px * py) + pry * px + (prx + 1)) :null;
        if (left != null) {
            MPI_Isend(send_left, fsize, F, left, 0, world, &req[0]);
            MPI_Irecv(recv_left, fsize, F, left, 1, world, &req[1]);
        } else {req[0] = rnull; req[1] = rnull;
        }
        if (right != null) {
            MPI_Isend(send_right, fsize, F, right, 1, world, &req[2]);
            MPI_Irecv(recv_right, fsize, F, right, 0, world, &req[3]);
        } else {req[2] = rnull; req[3] = rnull;
        }
        MPI_Waitall(4, req, ignore);
        if (left != null) {
            f(z,1,blnz+1) {
                f(y,1,blny+1) {
                    int index = (z-1) * blny +(y - 1);
                    padded[z *(paddny*paddnx) + y* paddnx + 0] = recv_left[index];
                }
            }
        } else {
            f(z, 1,blnz+1) {
                f(y,1,blny+1) {
                    int idx_inside =z *(paddny *paddnx)+y* paddnx + 1;
                    int idx_out = z * (paddny * paddnx) + y * paddnx + 0;
                    padded[idx_out] = padded[idx_inside];
                }
            }
        }
        if (right!= null) {
            f(z, 1,blnz + 1) {
                f(y,1,blny + 1) {
                    int index = (z - 1) * blny + (y - 1);
                    padded[z * (paddny * paddnx) + y * paddnx + (blnx + 1)] = recv_right[index];
                }}
        } else{
            f(z,1,blnz + 1) {
                f(y,1,blny+ 1) {
                    int idx_inside= z * (paddny * paddnx) + y * paddnx + blnx;
                    int idx_out =z *(paddny*paddnx) + y * paddnx + (blnx + 1);
                    padded[idx_out] = padded[idx_inside];
                }
            }
        }
        /* --- Halo Exchange in Y Direction --- */
        int fsize_y=blnx * blnz;
        float send_up[fsize_y], recv_up[fsize_y];
        float send_down[fsize_y], recv_down[fsize_y];
        f(z, 1,blnz+ 1) {
            f(x, 1,blnx + 1) {
                int index = (z-1)*blnx + (x - 1);
                send_up[index] = padded[z * (paddny * paddnx) + 1 * paddnx + x];
                send_down[index] = padded[z * (paddny * paddnx) + blny * paddnx + x];
            }
        }
        MPI_Request req2[4];
        int up = (pry >0)?(prz * (px * py) + (pry - 1) * px + prx) : null;
        int down = (pry <py - 1)? (prz * (px * py) + (pry + 1) * px + prx) : null;
        if (up != null){
            MPI_Isend(send_up, fsize_y, F, up, 2, world, &req2[0]);
            MPI_Irecv(recv_up, fsize_y, F, up, 3, world, &req2[1]);
        } else{
            req2[0]=rnull;req2[1] = rnull;
        }
        if (down!=null) {
            MPI_Isend(send_down, fsize_y, F, down, 3, world, &req2[2]);
            MPI_Irecv(recv_down, fsize_y, F, down, 2, world, &req2[3]);
        } else {
            req2[2]=rnull; req2[3]=rnull;
        }
        MPI_Waitall(4, req2, ignore);
        if (up != null) {
            f(z, 1,blnz + 1) {
                f(x, 1,blnx + 1) {
                    int index = (z - 1) * blnx + (x - 1);
                    padded[z * (paddny * paddnx) + 0 * paddnx + x] = recv_up[index];
                }
            }
        } else {
            f(z, 1,blnz + 1) {
                f(x, 1,blnx + 1) {
                    int idx_inside = z*(paddny * paddnx) + 1 * paddnx + x;
                    int idx_out = z*(paddny * paddnx) + 0 * paddnx + x;
                    padded[idx_out] =padded[idx_inside];
                }
            }
        }
        if (down!=null) {
            f(z, 1,blnz + 1) {
                f(x, 1,blnx + 1) {
                    int index =(z-1) * blnx + (x - 1);
                    padded[z * (paddny * paddnx) + (blny + 1) * paddnx + x] = recv_down[index];
                }
            }
        } else {
            f(z, 1,blnz+1) {
                f(x, 1,blnx+1) {
                    int idx_inside = z *(paddny *paddnx) + blny *paddnx + x;
                    int idx_out = z * (paddny*paddnx) + (blny+1) * paddnx + x;
                    padded[idx_out] = padded[idx_inside];
                }
            }
        }

        /* --- Halo Exchange in Z Direction --- */
        int fsize_z =blnx * blny;
        float send_front[fsize_z],recv_front[fsize_z];
        float send_back[fsize_z],recv_back[fsize_z];
        f(y, 1,blny + 1) {
            f(x,1, blnx + 1) {
                int index = (y-1) * blnx + (x - 1);
                send_front[index]=padded[1 *(paddny *paddnx) + y*paddnx + x];
                send_back[index]= padded[blnz* (paddny*paddnx) + y*paddnx + x];
            }
        }
        MPI_Request req3[4];
        int front = (prz>0)?((prz-1)*(px * py) + pry * px + prx) : null;
        int back  = (prz<pz - 1)? ((prz + 1) * (px * py) + pry * px + prx) : null;
        if (front!= null) {
            MPI_Isend(send_front, fsize_z, F, front, 4, world, &req3[0]);
            MPI_Irecv(recv_front, fsize_z, F, front, 5, world, &req3[1]);
        } else {
            req3[0] = rnull; req3[1] = rnull;
        }
        if (back != null) {
            MPI_Isend(send_back, fsize_z, F, back, 5, world, &req3[2]);
            MPI_Irecv(recv_back, fsize_z, F, back, 4, world, &req3[3]);
        } else {
            req3[2] = rnull; req3[3] = rnull;
        }
        MPI_Waitall(4, req3,ignore);
        if (front!= null) {
            f(y, 1,blny +1) {
                f(x, 1,blnx+ 1) {
                    int index =(y-1)* blnx + (x - 1);
                    padded[0 *(paddny *paddnx) + y*paddnx +x] =recv_front[index];
                }
            }
        } else {
            f(y, 1, blny + 1) {
                f(x, 1, blnx + 1) {
                    int idx_inside = 1 * (paddny * paddnx) + y * paddnx + x;
                    int idx_out = 0 * (paddny * paddnx) + y * paddnx + x;
                    padded[idx_out] = padded[idx_inside];
                }
            }
        }
        if (back != null) {
            f(y, 1,blny + 1) {
                f(x, 1,blnx + 1) {
                    int index =(y - 1) * blnx + (x - 1);
                    padded[(blnz + 1) * (paddny * paddnx) + y * paddnx + x] = recv_back[index];
                }
            }
        } else {
            f(y, 1,blny+ 1) {
                f(x, 1, blnx + 1) {
                    int idx_inside =blnz * (paddny * paddnx) + y * paddnx + x;
                    int idx_out =(blnz + 1) * (paddny * paddnx) + y * paddnx + x;
                    padded[idx_out] =padded[idx_inside];
                }
            }
        }
        
        /* --- Local Extrema Computation --- */
        f(z, 1, blnz + 1) {
            f(y, 1, blny + 1) {
                f(x, 1, blnx + 1) {
                    int idx = z * (paddny * paddnx) + y * paddnx + x;
                    float center = padded[idx];
                    int is_min = 1, is_max = 1;
                    float neigh[6];
                    neigh[0] =padded[z *(paddny * paddnx) + y *paddnx +(x - 1)];
                    neigh[1] =padded[z *(paddny * paddnx) + y *paddnx +(x + 1)];
                    neigh[2] =padded[z *(paddny * paddnx) + (y - 1) *paddnx +x];
                    neigh[3] =padded[z *(paddny * paddnx) + (y + 1) *paddnx +x];
                    neigh[4] =padded[(z - 1)* (paddny * paddnx) + y *paddnx +x];
                    neigh[5] =padded[(z + 1)* (paddny * paddnx) + y *paddnx +x];
                    //checking if neighbours exist or not
                    int gx = startx +(x - 1);
                    int gy = starty +(y - 1);
                    int gz = startz +(z - 1);
                    int domain_exist[6] = {gx > 0,
                                            gx <nx - 1,
                                            gy >0,
                                            gy< ny - 1,
                                            gz >0,
                                            gz< nz - 1 };
                    rep(n, 6) {if (!domain_exist[n]) continue;
                        if (neigh[n]<=center)is_min = 0;
                        if (neigh[n]>=center)is_max = 0;
                    }
                    if (is_min)mincount[t]++;
                    if (is_max)maxcount[t]++;
                    if (center < globalmins[t])globalmins[t] = center;
                    if (center > globalmaxs[t])globalmaxs[t] = center;
                }
            }
        }
    }

    /*----- Global Reduction and Output-------*/
    int *glob_mincount =NULL, *glob_maxcount =NULL;
    float *glob_globalmin =NULL, *glob_globalmax =NULL;
    if (rank == 0) {
        glob_mincount=(int *) malloc(nc * sizeof(int));
        glob_maxcount=(int *) malloc(nc * sizeof(int));
        glob_globalmin=(float *) malloc(nc * sizeof(float));
        glob_globalmax =(float *) malloc(nc * sizeof(float));
    }
    rep(t, nc) {
        MPI_Reduce(&mincount[t],rank== 0? &glob_mincount[t] : NULL, 1, MPI_INT, MPI_SUM, 0, world);
        MPI_Reduce(&maxcount[t],rank== 0? &glob_maxcount[t] : NULL, 1, MPI_INT, MPI_SUM, 0, world);
        MPI_Reduce(&globalmins[t],rank ==0? &glob_globalmin[t] : NULL, 1, F, MPI_MIN, 0, world);
        MPI_Reduce(&globalmaxs[t],rank == 0? &glob_globalmax[t] : NULL, 1, F, MPI_MAX, 0, world);
    }
    MPI_Barrier(world);
    time3 = MPI_Wtime();

    double local_read_time = time2-time1;
    double local_compute_time = time3-time2;
    double local_total_time = time3-time1;

    double max_read,max_compute,max_total;
    MPI_Reduce(&local_read_time,&max_read, 1, MPI_DOUBLE, MPI_MAX, 0, world);
    MPI_Reduce(&local_compute_time,&max_compute, 1, MPI_DOUBLE, MPI_MAX, 0, world);
    MPI_Reduce(&local_total_time,&max_total,1, MPI_DOUBLE, MPI_MAX, 0, world);

    if (rank == 0) {
        FILE *ofp = fopen(outputfile, "w");
        if (!ofp) {
            printf("Error opening output file %s\n", outputfile);
            final;
            return 1;
        }
        rep(t, nc) {
            fprintf(ofp, "(%d, %d)", glob_mincount[t], glob_maxcount[t]);
            if (t<nc - 1) fprintf(ofp, ", ");
        }
        fprintf(ofp, "\n");
        rep(t, nc) {
            fprintf(ofp, "(%.4f, %.4f)", glob_globalmin[t], glob_globalmax[t]);
            if (t<nc - 1) fprintf(ofp, ", ");
        }
        fprintf(ofp, "\n");
        fprintf(ofp, "%lf %lf %lf\n", max_read, max_compute, max_total);
        fclose(ofp);
        free(glob_mincount);
        free(glob_maxcount);
        free(glob_globalmin);
        free(glob_globalmax);
    }

    free(local_data);
    MPI_Comm_free(&slab_comm);
    final;
    return 0;
}
