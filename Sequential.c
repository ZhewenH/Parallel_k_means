#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <sys/time.h>
#include <string.h>

struct Point {
    int cluster;
    double *features;
};

void read_data(char *path, int num_clusters, int *num_points, int *num_features, struct Point **points) {
    FILE *file = fopen(path, "r");
    fscanf(file, "%d,%d", num_points, num_features);

    // Point initializations
    *points = (struct Point *) malloc((*num_points) * sizeof(struct Point));
    if (*points == NULL) {
		printf("Error: Memory allocation failed");
        exit(1);
	}

    for (int i = 0; i < *num_points; i++) {
        (*points)[i].features = (double *) malloc(*num_features * sizeof(double));
        if ((*points)[i].features == NULL) {
            printf("Error: Memory allocation for features failed");
            exit(1);
        }
    }

    for (int i = 0; i < *num_points; i++) {
        // Change to initiate cluster assignment first to make the fixed start of each algorithms
        (*points)[i].cluster = i % num_clusters;
        for (int j = 0; j < *num_features; j++) {
            fscanf(file, "%lf", &(*points)[i].features[j]);
            // Consume comma if not the last feature
            if (j < *num_features - 1) {
                fgetc(file);
            }
        }
    }
    fclose(file);
}

void initialize_centroids(int num_clusters, int num_features, struct Point **centroids) {
    *centroids = (struct Point *) malloc(num_clusters * sizeof(struct Point));
    if (*centroids == NULL){
		printf("Error: Memory allocation failed");
        exit(1);
	}

    for (int i = 0; i < num_clusters; i++) {
        (*centroids)[i].features = (double *) malloc(num_features * sizeof(double));
        if ((*centroids)[i].features == NULL) {
            printf("Error: Memory allocation for features failed");
            exit(1);
        }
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

void update_centroids(struct Point *points, struct Point *centroids, int num_clusters, int num_points, int num_features) {
    struct Point *new_centroids = (struct Point *)malloc(sizeof(struct Point) * num_clusters);
    int *counts = (int *)malloc(sizeof(int) * num_clusters);

    for (int i = 0; i < num_clusters; i++) {
        counts[i] = 0;
        new_centroids[i].features = (double *)malloc(sizeof(double) * num_features);
        for (int f = 0; f < num_features; f++) {
            new_centroids[i].features[f] = 0.0;
        }
    }

    for (int i = 0; i < num_points; i++) {
        int c = points[i].cluster;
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

void output(struct Point *points, int num_points, char *output_filename, double t_comp, double t_total) {
    FILE *fp = fopen(output_filename, "w");
    if (fp == NULL) {
        fprintf(stderr, "can't open output file %s\n", output_filename);
        exit(1);
    }

    for (int i = 0; i < num_points; i++) {
        fprintf(fp, "Point %d is in Cluster %d\n", i, points[i].cluster);
    }
    fclose(fp);

    FILE *fp_time = fopen("time.txt", "a");
    if (fp_time == NULL) {
        fprintf(stderr, "can't open input file \"time.txt\"\n");
        exit(1);
    }

    fprintf(fp_time, "Sequential Algorithm computation time:\t%f\n", t_comp);
    fprintf(fp_time, "Sequential Algorithm total time:\t%f\n", t_total);
    fprintf(fp_time, "\n");

    fclose(fp_time);
}

int main(int argc, char *argv[]) {
    // Time measurement
    struct timeval t_begin;
    struct timeval begin, end;
    gettimeofday(&begin, 0);

    int num_points, num_features, num_clusters, iterations;
    struct Point *points, *centroids;

    if (argc != 4) {
        fprintf(stderr, "Usage: %s <Clusters> <Iterations> <Input>\n", argv[0]);
        return 1;
    }
    
    num_clusters = atoi(argv[1]);
    iterations = atoi(argv[2]);
    char *path = argv[3];

    read_data(path, num_clusters, &num_points, &num_features, &points);
    initialize_centroids(num_clusters, num_features, &centroids);

    int iter = 0;
    gettimeofday(&t_begin, 0);
    while (iter < iterations) {
        update_centroids(points, centroids, num_clusters, num_points, num_features);
        for (int i = 0; i < num_points; i++) {
            points[i].cluster = find_cluster(points[i], centroids, num_clusters, num_features);
        }

        iter++;
    }
    gettimeofday(&end, 0);

    long t_seconds = end.tv_sec - t_begin.tv_sec;
    long t_microseconds = end.tv_usec - t_begin.tv_usec;
    double t_comp = t_seconds + t_microseconds * 1e-6; // tcomp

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
    snprintf(final_filename, 512, "sequencial_results_%s.txt", clean_name);

    output(points, num_points, final_filename, t_comp, t_total);

	for (int i = 0; i < num_points; i++) {
        free(points[i].features);
    }
    for (int i = 0; i < num_clusters; i++) {
        free(centroids[i].features);
    }
    free(points);
    free(centroids);

    return 0;
}
