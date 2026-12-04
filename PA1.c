#include <mpi.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include <sys/time.h>
#include <string.h>
#include <stddef.h> 

#define MAX_FEATURES 20  

struct Point {
    int cluster;
    double features[MAX_FEATURES];
};

void read_data(char *path, int num_clusters, int *num_points, int *num_features, struct Point **points) {
    FILE *file = fopen(path, "r");
    fscanf(file, "%d,%d", num_points, num_features);

    // Point initializations
    *points = (struct Point *) malloc((*num_points) * sizeof(struct Point));
    if (*points == NULL) {
        printf("Error: Memory allocation failed");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    for (int i = 0; i < (*num_points); i++) {
        // Change to initiate cluster assignment first to make the fixed start of each algorithms
        (*points)[i].cluster = i % num_clusters; 
        for (int j = 0; j < (*num_features); j++) {
            fscanf(file, "%lf", &(*points)[i].features[j]);
            // Consume comma if not the last feature
            if (j < (*num_features) - 1) {
                fgetc(file); 
            }
        }
    }
    fclose(file);
}

void initialize_centroids(int num_clusters, struct Point **centroids) {
    *centroids = (struct Point *)malloc(sizeof(struct Point) * num_clusters);
    if (*centroids == NULL) {
        printf("Error: Memory allocation failed");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

double calculate_distance(struct Point a, struct Point b, int num_features) {
    double sum = 0.0;
    for (int i = 0; i < num_features; i++) {
        double diff = a.features[i] - b.features[i];
        sum += diff * diff;
    }
    return sqrt(sum);
}

int find_cluster(struct Point point, struct Point *centroids, int num_clusters, int num_features) {
    int nearest_cluster = 0;
    double min_dist = calculate_distance(point, centroids[0], num_features);
    
    for (int i = 1; i < num_clusters; i++) {
        double dist = calculate_distance(point, centroids[i], num_features);
        if (dist < min_dist) {
            min_dist = dist;
            nearest_cluster = i;
        }
    }
    return nearest_cluster;
}

void update_centroids(struct Point *points, int *clusters, struct Point *centroids, int num_clusters, int num_points, int num_features) {
    struct Point *new_centroids = (struct Point *)malloc(sizeof(struct Point) * num_clusters);
    int *counts = (int *)malloc(sizeof(int) * num_clusters);

    for (int i = 0; i < num_clusters; i++) {
        counts[i] = 0;
        for (int f = 0; f < num_features; f++) {
            new_centroids[i].features[f] = 0.0;
        }
    }

    for (int i = 0; i < num_points; i++) {
        int c = clusters[i];
        if (c < 0 || c >= num_clusters) continue; 
        counts[c]++;
        for (int f = 0; f < num_features; f++) {
            new_centroids[c].features[f] += points[i].features[f];
        }
    }

    for (int i = 0; i < num_clusters; i++) {
        if (counts[i] > 0) {
            for (int f = 0; f < num_features; f++) {
                centroids[i].features[f] = new_centroids[i].features[f] / counts[i];
            }
        } 
    }
    free(new_centroids);
    free(counts);
}

void output(struct Point *points, int num_points, char *output_filename, double t_comm1, double t_comm2, double t_comm3, double max_comp1, double max_comp2, double t_total){
    FILE *fp = fopen(output_filename, "w");
    if(fp == NULL) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    for (int i = 0; i < num_points; i++) {
        fprintf(fp, "Point %d is in Cluster %d\n", i, points[i].cluster);
    }
    fclose(fp);

    FILE *fp_time = fopen("time.txt", "a");
    if(fp_time == NULL) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    double t_comp = max_comp1 + max_comp2;
    double t_comm = t_comm1 + t_comm2 + t_comm3;

    fprintf(fp_time, "Parallel Algorithm 1 communication time 1:\t%f\n", t_comm1);
    fprintf(fp_time, "Parallel Algorithm 1 communication time 2:\t%f\n", t_comm2);
    fprintf(fp_time, "Parallel Algorithm 1 communication time 3:\t%f\n", t_comm3);
    fprintf(fp_time, "Parallel Algorithm 1 total communication time:\t%f\n", t_comm);
    fprintf(fp_time, "Parallel Algorithm 1 computation time 1:\t%f\n", max_comp1);
    fprintf(fp_time, "Parallel Algorithm 1 computation time 2:\t%f\n", max_comp2);
    fprintf(fp_time, "Parallel Algorithm 1 total computation time:\t%f\n", t_comp);
    fprintf(fp_time, "Parallel Algorithm 1 total time:\t%f\n", t_total);
    fprintf(fp_time, "\n");

    fclose(fp_time);
}

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Time measurement
    double t_comp1 = 0.0, t_comp2 = 0.0;
    double t_comm1 = 0.0, t_comm2 = 0.0, t_comm3 = 0.0;
    double t_begin, t_end;
    struct timeval begin, end;
    gettimeofday(&begin, 0);

    int num_points, num_features, num_clusters, iterations;
    struct Point *points, *centroids;

    if (argc != 4) {
        if (rank == 0) fprintf(stderr, "Usage: %s <Clusters> <Iterations> <Input>\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    num_clusters = atoi(argv[1]);
    iterations = atoi(argv[2]);
    char *path = argv[3];

    int job_size, job_done; 
    int base_job, remainder;
    int *assignments = NULL;
    
    MPI_Datatype MPI_POINT;
    MPI_Datatype types[2] = {MPI_INT, MPI_DOUBLE};
    int block_lengths[2] = {1, MAX_FEATURES};
    MPI_Aint displacements[2] = {
        offsetof(struct Point, cluster),
        offsetof(struct Point, features)
    };
    MPI_Type_create_struct(2, block_lengths, displacements, types, &MPI_POINT);
    MPI_Type_commit(&MPI_POINT);

    // SLAVE PROCESS
    if (rank != 0) {
        // comm1
        t_begin = MPI_Wtime();
        MPI_Recv(&job_size, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&num_features, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        t_end = MPI_Wtime();
        t_comm1 += (t_end - t_begin);
        
        initialize_centroids(num_clusters, &centroids);

        points = (struct Point *)malloc(sizeof(struct Point) * job_size);
        assignments = (int *)malloc(sizeof(int) * job_size);

        // comm1
        t_begin = MPI_Wtime();
        MPI_Recv(points, job_size, MPI_POINT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        t_end = MPI_Wtime();
        t_comm1 += (t_end - t_begin);

        while (1) {
            // comm3
            t_begin = MPI_Wtime();
            MPI_Bcast(&job_done, 1, MPI_INT, 0, MPI_COMM_WORLD);
            if (job_done == 1) break; 

            MPI_Bcast(centroids, num_clusters, MPI_POINT, 0, MPI_COMM_WORLD);
            t_end = MPI_Wtime();
            t_comm3 += (t_end - t_begin);

            // comp1
            t_begin = MPI_Wtime();
            for (int i = 0; i < job_size; i++) {
                assignments[i] = find_cluster(points[i], centroids, num_clusters, num_features);
            }
            t_end = MPI_Wtime();
            t_comp1 += (t_end - t_begin);

            // comm2
            MPI_Barrier(MPI_COMM_WORLD); 
            t_begin = MPI_Wtime();
            MPI_Send(assignments, job_size, MPI_INT, 0, 0, MPI_COMM_WORLD);
            t_end = MPI_Wtime();
            t_comm2 += (t_end - t_begin);
        }
        
        free(centroids);
        free(points);
        free(assignments);

        double max_comp1 = 0.0;
        double max_comp2 = 0.0;
        MPI_Reduce(&t_comp1, &max_comp1, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&t_comp2, &max_comp2, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    }

    // MASTER PROCESS
    else {
        read_data(path, num_clusters, &num_points, &num_features, &points);
        if (num_features > MAX_FEATURES) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        initialize_centroids(num_clusters, &centroids);
        
        assignments = (int *)malloc(sizeof(int) * num_points);
        for (int i = 0; i < num_points; i++) {
            assignments[i] = points[i].cluster;
        }

        int workers = size - 1;
        base_job = num_points / workers;
        remainder = num_points % workers;
        int offset = 0;

        // comm1
        t_begin = MPI_Wtime();
        for (int i = 1; i < size; i++) {
            int count = base_job;
            if ((i - 1) < remainder) count++;
            MPI_Send(&count, 1, MPI_INT, i, 0, MPI_COMM_WORLD);
            MPI_Send(&num_features, 1, MPI_INT, i, 0, MPI_COMM_WORLD);
            MPI_Send(&points[offset], count, MPI_POINT, i, 0, MPI_COMM_WORLD);
            offset += count;
        }
        t_end = MPI_Wtime();
        t_comm1 += (t_end - t_begin);

        int iter = 0;
        while (iter < iterations) {
            // comp2
            t_begin = MPI_Wtime();
            update_centroids(points, assignments, centroids, num_clusters, num_points, num_features);
            t_end = MPI_Wtime();
            t_comp2 += (t_end - t_begin);

            job_done = 0; 
            // comm3
            t_begin = MPI_Wtime();
            MPI_Bcast(&job_done, 1, MPI_INT, 0, MPI_COMM_WORLD);
            MPI_Bcast(centroids, num_clusters, MPI_POINT, 0, MPI_COMM_WORLD);
            t_end = MPI_Wtime();
            t_comm3 += (t_end - t_begin);
            
            offset = 0;

            // comm2
            MPI_Barrier(MPI_COMM_WORLD); 
            t_begin = MPI_Wtime();
            for (int i = 1; i < size; i++) {
                int count = base_job;
                if ((i - 1) < remainder) count++;
                MPI_Recv(&assignments[offset], count, MPI_INT, i, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                offset += count;
            }
            t_end = MPI_Wtime();
            t_comm2 += (t_end - t_begin);

            iter++;
        }
        
        job_done = 1;
        t_begin = MPI_Wtime();
        MPI_Bcast(&job_done, 1, MPI_INT, 0, MPI_COMM_WORLD);
        t_end = MPI_Wtime();
        t_comm3 += (t_end - t_begin);

        for (int i = 0; i < num_points; i++) points[i].cluster = assignments[i]; 

        gettimeofday(&end, 0);
        long seconds = end.tv_sec - begin.tv_sec;
        long microseconds = end.tv_usec - begin.tv_usec;
        double t_total = seconds + microseconds * 1e-6;

        char *input_path = argv[3]; 
        char *base_name = strrchr(input_path, '/');
        base_name = (base_name) ? base_name + 1 : input_path;
        char clean_name[256];
        strncpy(clean_name, base_name, 255);
        clean_name[255] = '\0';
        char *ext = strrchr(clean_name, '.');
        if (ext) *ext = '\0';
        char final_filename[512];
        snprintf(final_filename, 512, "parallel_results_1_%s.txt", clean_name);

        double max_comp1 = 0.0;
        double max_comp2 = 0.0;
        MPI_Reduce(&t_comp1, &max_comp1, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&t_comp2, &max_comp2, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        output(points, num_points, final_filename, t_comm1, t_comm2, t_comm3, max_comp1, max_comp2, t_total);

        free(points);
        free(centroids);
        free(assignments);
    }

    MPI_Type_free(&MPI_POINT);
    MPI_Finalize();
    return 0;
}