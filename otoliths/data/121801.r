#' @title 3D Meshes Dataset of Sagittal Otoliths from 22 Fish Species in the English Channel and North Sea
#' @author Nicolas Andrialovanirina, Remi Laffont

# This script identifies meshes with holes,
# delete non otolith artefacts and
# put landmarks points on 3D otoliths

# packages and work directory ####

# how to install the necessary packages
# install.packages("processx")
# install.packages("rlang")
# install.packages("ps")
# install.packages("rstudioapi")
# install.packages("devtools")
# devtools::install_github("morphOptics/digit3DLand", local=FALSE)
# install.packages("digit3DLand")
# install.packages("dplyr")
# install.packages("Rvcg")

# changing work directory (folder meshes location)
your_directory <- rstudioapi::selectDirectory() # changes depending on the directory in which your .stl meshes are stored
subdir4mesh <- "ply_meshes"

# load packages
library("devtools")
library("digit3DLand")
library("dplyr")
library("Rvcg")

# function used for computing b in the genus formula ####
find_isolated_cycles <- function(edges){
  
  # warning: only valid for 2-manifold meshes...
  
  # Extracts only border edges
  edges <- edges[edges[,4]==1, ]

  # Initialize the list that will store all detected boundary cycles
  Lcycles <- list()
  
  # Search for border cycles (only if some border edges exists)
  if (nrow(edges) > 0){
   
    # Initialize the stop condition for the main loop
    STOP <- FALSE
    
    # Counter for the number of cycles found
    cpt <- 0
    
    # Loop until all edges have been processed
    while(!STOP){
      
      # Initialize the stop condition for the inner loop (one cycle)
      Stop <- FALSE
      
      # Start a new cycle from the first available boundary edge
      pere <- init_pere <- edges[1,1] # Start node of the edge
      fils <- edges[1,2]              # End node of the edge
      
      # Mark this edge as used
      edges[1,] <- NA
      
      # Initialize the current cycle with the start node
      Cycle <- pere
      
      # Loop to follow connected boundary edges until the cycle is closed
      while(!Stop){
        # Move forward in the cycle and stocks cycle path
        pere <- fils
        Cycle <- c(Cycle, pere)
        
        # Find the next edge connected to 'fils'
        idx <- which(edges[,1:2]==fils, TRUE) # Locate the row and column
        idx[2] <- 3-idx[2] # Flip between column 1 and 2 to get the other vertex of the edge
        fils <- edges[idx[1], idx[2]] # Get the next vertex
        edges[idx[1],] <- NA # Mark this edge as used
        
        # If the cycle returns to the starting point, stop
        if (fils==init_pere){
          Stop <- TRUE
        }
      }
      
      # Remove all NA (used) edges from the list
      edges <- edges[!is.na(edges[,1]),]
      
      # Increment the cycle counter
      cpt <- cpt+1

      # Save the found cycle
      Lcycles[[cpt]] <- Cycle
      
      # Stop when no more edges are left
      if (nrow(edges)<1){
        STOP <- TRUE
      }
    }
  }
  
  return(Lcycles)
}

# delete non otolith artefact/count genus/save ply ####

# list of files with the .stl extension in work directory
stl_names <- list.files(path = your_directory, pattern="\\.stl$", full.names = TRUE)
Nstl <- length(stl_names)

# loop to explore all meshes in order to delelte non-otolith artefact and identify mesh with hole
Vol <- Area <- vector()# some initializations
for (i in 1:Nstl){ # browse all meshes by file names
  
  if (file.exists(stl_names[i])){ # test if mesh file names exist in the work directory
    
    print(paste0("Processing following mesh file: ", basename(stl_names[i])))
    
    msh <- vcgImport(stl_names[i], silent=TRUE) # import 3D mesh into the msh object

    # remove non otolith artefacts
    msh <- vcgIsolated(msh, silent = TRUE)
    
    # index calculation in Euler formula
    
    #V: number of vertices
    V <- ncol(msh$vb)
    
    #E: number of edges
    edges <- vcgGetEdge(msh)
    E <- nrow(edges)
    
    #F: number of faces
    Fa <- ncol(msh$it)
    
    #b: number of borders of the 3D mesh
    cyc <- find_isolated_cycles(edges)
    b <- length(cyc)
    
    if (b==0){
      
      #g: genus, number of holes
      g <- 1 - 0.5 * (V - E + Fa + b)
      
      if (g==0){ # if no hole
        
        # compute volume and area for this mesh
        Vol[gsub("\\.stl", "", basename(stl_names[i]))] <- vcgVolume(msh)
        Area[gsub("\\.stl", "", basename(stl_names[i]))] <- vcgArea(msh)
        
        path <- file.path(your_directory, subdir4mesh) 
        
        if (!dir.exists(path)){ # test if created path already exists
          dir.create(path) # create it if needed
        }
        # save mesh as ply in path
        vcgPlyWrite(msh, file.path(path, gsub("\\.stl", "\\.ply", basename(stl_names[i])))) 
        
      }else{
        print(paste0(basename(stl_names[i]), " has genus: ", g)) # show number of holes
        
      }
      
      
    }else{
      print(paste0(basename(stl_names[i]), " has border elements: ", b)) # display number border
    }
  }
}



# put landmarks on meshes ####

# define number of landmarks to be taken and deactivate the template option
# during digitization
TeOpt <- setTemplOptions(fixed=6, template=FALSE)

# define the path options for mesh digitization
FiOpt <- setFileOptions(subdir4mesh, sdir=your_directory) 

# manually digitize 6 landmarks as shown in Figure 3 (follow the instruction in
# the console)
A <- digitMesh(subdir4mesh, fixed=6, FiOpt=FiOpt, TeOpt=TeOpt)

# compute some metrics landmark coordinates ####
metrics <- cbind(length = sqrt(colSums((A[1,,]-A[2,,])^2)), # distance ldmk1-ldmd2
                 width = sqrt(colSums((A[3,,]-A[4,,])^2)), # distance ldmk3-ldmd4
                 height = sqrt(colSums((A[5,,]-A[6,,])^2))) # distance ldmk5-ldmd6

# Add area and volume to metrics
metrics <- cbind(metrics,
                 area = Area[rownames(metrics)], # add area to metrics
                 volume = Vol[rownames(metrics)])  # add volume to metrics

# Convert all metrics into millimeters (mm) ####
# These metrics are in pixels. To convert them to millimeters (mm)
# you need the voxel size information of the scanned otolith
# (available in the CSV file)

# Load the resolution parameters from CSV
params <- read.csv("param_otoliths.csv", encoding = "latin1") # Must contain columns: ID and Resolution_µm
params <- subset(params, select = c("ID", "Resolution_µm")) # Select only : ID and Resolution_µm

# Ensure 'metrics' has an ID column and matches param_otoliths.csv by ID
# If it doesn't, you'll need to add or align the IDs accordingly

# Convert to data frame to make dplyr work smoothly
metrics <- as.data.frame(metrics)

# Add ID as a column if it's stored as row names
metrics$ID <- rownames(metrics)

# Merge resolution info
metrics_joined <- merge(metrics, params, by = "ID")

# Perform conversion for each row using the correct Resolution_µm
metrics_in_mm <- metrics_joined %>%
  mutate(
    mm_per_pixel = Resolution_µm / 1000,
    mm2_per_pixel2 = mm_per_pixel ^ 2,
    mm3_per_pixel3 = mm_per_pixel ^ 3,
    
    # Convert dimensions
    length = length * mm_per_pixel,
    width = width * mm_per_pixel,
    height = height * mm_per_pixel,
    area = area * mm2_per_pixel2,
    volume = volume * mm3_per_pixel3
  ) %>%
  # Remove intermediate columns if you don't want them
  select(-mm_per_pixel, -mm2_per_pixel2, -mm3_per_pixel3, -Resolution_µm)

# Optional: write the converted metrics to file
# write.csv(metrics_in_mm, "metrics_in_mm.csv", row.names = FALSE)
