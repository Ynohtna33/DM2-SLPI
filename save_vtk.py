from numpy import *

def save_vtk(file_vtk, file_num, U, file_vtk_dest):
    """ Saves a vtk file with a solution U
    Usage : save_vtk(file_source_vtk, file_number, U, file_dest_vtk)
    file_source_vtk : vtk file with the initial mesh
    file_number : number of mesh vertices for each degree of freedom
    U : solution that will be saved in the destination file
    file_dest_vtk : destination file
    """
    fid = open(file_vtk, mode='r');
    lignes_vtk = fid.readlines()
    fid.close();
    kp = 0;
    for k in range(len(lignes_vtk)):
        if (lignes_vtk[k].startswith("POINT_DATA")):
            kp = k+3;
            break;

    fid = open(file_vtk_dest, mode='w')
    for k in range(kp):
        fid.write(lignes_vtk[k]);

    num = loadtxt(file_num);
    for k in range(len(num)):
        fid.write(str(U[int(num[k])]) + "\n");

    fid.close()


