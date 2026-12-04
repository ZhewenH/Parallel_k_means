#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>
#include <mpi.h>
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

    for (int i = 0; i < *num_points; i++) {
        // Change to initiate cluster assignment first to make the fixed start of each algorithms
        (*points)[i].cluster = i % num_clusters;
        for (int j = 0; j < *num_features; j++) {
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
    *centroids = (struct Point *) malloc(num_clusters * sizeof(struct Point));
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

void compute_sums(struct Point *points, int num_points, int num_features, int num_clusters, int *local_counts, double *local_sums) {
    // Reset local buffers
    for (int j = 0; j < num_clusters; j++) {
        local_counts[j] = 0;
        for (int f = 0; f < num_features; f++) {
            local_sums[j * num_features + f] = 0.0;
        }
    }
    
    // Sum features locally
    for (int i = 0; i < num_points; i++) {
        int c = points[i].cluster;
        local_counts[c]++;
        for (int f = 0; f < num_features; f++) {
            local_sums[c * num_features + f] += points[i].features[f];
        }
    }
}

void update_centroids(struct Point *centroids, int num_clusters, int num_features, int *global_counts, double *global_sums) {
    for (int j = 0; j < num_clusters; j++) {
        if (global_counts[j] > 0) {
            for (int f = 0; f < num_features; f++) {
                centroids[j].features[f] = global_sums[j * num_features + f] / global_counts[j];
            }
        }
    }
}

void output(struct Point *points, int num_points, char *output_filename, double t_comm1, double t_comm2, double t_comm3, double t_comm4, double t_comp1, double t_comp2, double t_total){
    FILE *fp = fopen(output_filename, "w");
    if(fp == NULL) {
        fprintf(stderr,"can't open output file %s\n", output_filename);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    for (int i = 0; i < num_points; i++) {
        fprintf(fp, "Point %d is in Cluster %d\n", i, points[i].cluster);
    }
    fclose(fp);

    FILE *fp_time = fopen("time.txt", "a");
    if(fp_time == NULL) {
        fprintf(stderr,"can't open input file \"time.txt\"\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    double t_comp = t_comp1 + t_comp2;
    double t_comm = t_comm1 + t_comm2 + t_comm3 + t_comm4;

    fprintf(fp_time, "Parallel Algorithm 2 communication time 1:\t%f\n", t_comm1);
    fprintf(fp_time, "Parallel Algorithm 2 communication time 2:\t%f\n", t_comm2);
    fprintf(fp_time, "Parallel Algorithm 2 communication time 3:\t%f\n", t_comm3);
    fprintf(fp_time, "Parallel Algorithm 2 communication time 4:\t%f\n", t_comm4);
    fprintf(fp_time, "Parallel Algorithm 2 total communication time:\t%f\n", t_comm);
    fprintf(fp_time, "Parallel Algorithm 2 computation time 1:\t%f\n", t_comp1);
    fprintf(fp_time, "Parallel Algorithm 2 computation time 2:\t%f\n", t_comp2);
    fprintf(fp_time, "Parallel Algorithm 2 total computation time 1:\t%f\n", t_comp);
    fprintf(fp_time, "Parallel Algorithm 2 total time:\t%f\n", t_total);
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
    double t_comm1 = 0.0, t_comm2 = 0.0, t_comm3 = 0.0, t_comm4 = 0.0;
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

    struct Point *process_points;
    int base_job, remainder;

    if (rank == 0) {
        read_data(path, num_clusters, &num_points, &num_features, &points);

        if (num_features > MAX_FEATURES) {
            printf("Error: Input features (%d) exceed MAX_FEATURES (%d)\n", num_features, MAX_FEATURES);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    // comm1
    t_begin = MPI_Wtime();
    MPI_Bcast(&num_points, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&num_features, 1, MPI_INT, 0, MPI_COMM_WORLD);
    t_end = MPI_Wtime();
    t_comm1 += (t_end - t_begin);
    
    if (rank != 0) {
        points = (struct Point *) malloc(num_points * sizeof(struct Point));
        if (points == NULL) {
            printf("Error: Memory allocation failed");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    initialize_centroids(num_clusters, &centroids);

    // MPI datatype definition for Point struct
    MPI_Datatype MPI_POINT;
    MPI_Datatype T[2] = {MPI_INT, MPI_DOUBLE};
    int B[2] = {1, MAX_FEATURES};
    MPI_Aint D[2] = {
        offsetof(struct Point, cluster),
        offsetof(struct Point, features)
    };
    MPI_Type_create_struct(2, B, D, T, &MPI_POINT);
    MPI_Type_commit(&MPI_POINT);

    // Preparing the data distribution for each rank
    base_job = (num_points) / size;
    remainder = (num_points) % size;

    if (rank < (remainder)) {
        (base_job)++;
    }

    process_points = (struct Point *)malloc((base_job) * sizeof(struct Point));
    if (process_points == NULL) {
        printf("Error: Memory allocation failed");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // For Scatterv and Gatherv arguments
    int *offset = (int *)malloc(size * sizeof(int));
    int *scounts = (int *)malloc(size * sizeof(int));

    int process_num_points = num_points / size;
    int rem = num_points % size; 

    offset[0] = 0;
    for (int i = 0; i < size; ++i) {
        scounts[i] = process_num_points;
        if (i < rem) { 
            scounts[i]++; // Distribute remaining data points
        }
        
        if (i > 0) {
            offset[i] = offset[i-1] + scounts[i-1]; // Set start index for the next rank
        }       
    }

    // comm1
    t_begin = MPI_Wtime();
    MPI_Scatterv(points, scounts, offset, MPI_POINT, process_points, base_job, MPI_POINT, 0, MPI_COMM_WORLD);
    t_end = MPI_Wtime();
    t_comm1 += (t_end - t_begin);

    int *local_counts = (int *)malloc(num_clusters * sizeof(int));
    double *local_sums = (double *)malloc(num_clusters * num_features * sizeof(double));

    int *global_counts = NULL;
    double *global_sums = NULL;
    if (rank == 0) {
        global_counts = (int *)malloc(num_clusters * sizeof(int));
        global_sums = (double *)malloc(num_clusters * num_features * sizeof(double));
    }

    int iter = 0;
    while (iter < iterations) {
        // comp1
        t_begin = MPI_Wtime();
        compute_sums(process_points, base_job, num_features, num_clusters, local_counts, local_sums);
        t_end = MPI_Wtime();
        t_comp1 += (t_end - t_begin);

        // comm2
        MPI_Barrier(MPI_COMM_WORLD);
        t_begin = MPI_Wtime();
        MPI_Reduce(local_counts, global_counts, num_clusters, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(local_sums, global_sums, num_clusters * num_features, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        t_end = MPI_Wtime();
        t_comm2 += (t_end - t_begin);
        
        // Just use sum and count to update centroids
        if (rank == 0) {
            // comp2
            t_begin = MPI_Wtime();
            update_centroids(centroids, num_clusters, num_features, global_counts, global_sums);
            t_end = MPI_Wtime();
            t_comp2 += (t_end - t_begin);
        }
        
        // comm3
        t_begin = MPI_Wtime();
        MPI_Bcast(centroids, num_clusters, MPI_POINT, 0, MPI_COMM_WORLD);
        t_end = MPI_Wtime();
        t_comm3 += (t_end - t_begin);

        // comp1
        t_begin = MPI_Wtime();
        for (int i = 0; i < base_job; i++) {
            process_points[i].cluster = find_cluster(process_points[i], centroids, num_clusters, num_features);
        }
        t_end = MPI_Wtime();
        t_comp1 += (t_end - t_begin);

        iter++;
    }
    
    free(local_counts);
    free(local_sums);
    free(global_counts);
    free(global_sums);

    int *local_assignments = (int *)malloc(base_job * sizeof(int));
    for (int i = 0; i < base_job; i++) {
        local_assignments[i] = process_points[i].cluster;
    }

    int *global_assignments = NULL;
    if (rank == 0) {
        global_assignments = (int *)malloc(num_points * sizeof(int));
    }

    // Finall assignment gather (comm4)
    MPI_Barrier(MPI_COMM_WORLD);
    t_begin = MPI_Wtime();
    MPI_Gatherv(local_assignments, base_job, MPI_INT, global_assignments, scounts, offset, MPI_INT, 0, MPI_COMM_WORLD);
    t_end = MPI_Wtime();
    t_comm4 += (t_end - t_begin);

    double max_comp1 = 0.0;
    double max_comp2 = 0.0;

    MPI_Reduce(&t_comp1, &max_comp1, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comp2, &max_comp2, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    
    if(rank == 0){
        for (int i = 0; i < num_points; i++) {
            points[i].cluster = global_assignments[i];
        }
        free(global_assignments);
        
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
        snprintf(final_filename, 512, "parallel_results_2_%s.txt", clean_name);

        output(points, num_points, final_filename, t_comm1, t_comm2, t_comm3, t_comm4, max_comp1, max_comp2, t_total);
        free(points);
    }
    free(centroids);
    free(process_points);
    free(scounts);
    free(offset);

    MPI_Type_free(&MPI_POINT);
    MPI_Finalize();

    return 0;
}